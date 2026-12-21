# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Stateless multimodal context policy: window eviction, visual pinning, and reasoning replay."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

OMITTED_IMAGE = "[earlier image omitted]"
PIN_INITIAL_IMAGE_MODES = ("none", "head", "all")
REASONING_HISTORY_MODES = ("all", "current_turn", "none")
OVERVIEW_CAMERA_HINTS = ("head", "agentview", "overview", "global", "third_person")


@dataclass(frozen=True)
class ContextPolicy:
    """Immutable knobs governing image windowing, pinning, and reasoning replay.

    ``max_image_messages`` bounds the rolling window of recent image-bearing messages (0: unlimited).
    ``image_evict_batch`` (> 1) evicts oldest rolling messages in monotonic batches behind a chunk
    watermark so intermediate turns preserve an immutable KV-cache prefix.
    ``pin_initial_images`` retains initial observation images across window eviction:
    - ``"none"`` (default): no automatic pinning.
    - ``"head"``: pin overview/head camera(s) from the first image-bearing turn.
    - ``"all"``: pin all cameras from the first image-bearing turn.
    ``max_pinned_images`` caps total retained pinned frames in prefix-stable chronological order
    (<= 0: unlimited).
    """

    max_image_messages: int = 0
    image_evict_batch: int = 1
    pin_initial_images: str = "none"
    max_pinned_images: int = 0
    reasoning_history: str = "all"
    image_jpeg_quality: int = 95

    def __post_init__(self) -> None:
        pin_mode = str(self.pin_initial_images or "none").lower()
        if pin_mode not in PIN_INITIAL_IMAGE_MODES:
            raise ValueError(
                f"unsupported pin_initial_images {self.pin_initial_images!r}; expected one of {PIN_INITIAL_IMAGE_MODES}"
            )
        reason_mode = str(self.reasoning_history or "all").lower()
        if reason_mode not in REASONING_HISTORY_MODES:
            raise ValueError(
                f"unsupported reasoning_history {self.reasoning_history!r}; expected one of {REASONING_HISTORY_MODES}"
            )
        object.__setattr__(self, "pin_initial_images", pin_mode)
        object.__setattr__(self, "reasoning_history", reason_mode)


def image_part(
    rgb: np.ndarray,
    frame: Optional[str] = None,
    *,
    camera: Optional[str] = None,
    pinned: bool = False,
) -> Dict[str, Any]:
    """An internal image content part; converted to a data URL only when sent."""
    part: Dict[str, Any] = {"type": "image", "image": rgb, "frame": frame}
    if camera is not None:
        part["camera"] = camera
    if pinned:
        part["pinned"] = True
    return part


def text_part(text: str) -> Dict[str, Any]:
    """A text content part."""
    return {"type": "text", "text": text}


def is_overview_camera_part(part: Dict[str, Any]) -> bool:
    """Return True if an image part comes from a head/overview camera."""
    camera = str(part.get("camera") or "").lower()
    if camera:
        return any(hint in camera for hint in OVERVIEW_CAMERA_HINTS)
    frame = part.get("frame")
    if frame:
        name = Path(str(frame)).name.lower()
        return any(hint in name for hint in OVERVIEW_CAMERA_HINTS)
    return False


def _select_from_latest(
    messages: List[Dict[str, Any]],
    latest_pos: List[Tuple[int, int]],
    pinned_set: set[Tuple[int, int]],
    max_images: int,
) -> List[Tuple[int, int]]:
    """Prioritize pinned and overview cameras when capping within the latest turn."""
    if len(latest_pos) <= max_images:
        return list(latest_pos)
    pinned_tier: List[Tuple[int, int]] = []
    overview_tier: List[Tuple[int, int]] = []
    other_tier: List[Tuple[int, int]] = []
    for pos in latest_pos:
        part = messages[pos[0]]["content"][pos[1]]
        if pos in pinned_set:
            pinned_tier.append(pos)
        elif is_overview_camera_part(part):
            overview_tier.append(pos)
        else:
            other_tier.append(pos)
    return (pinned_tier + overview_tier + other_tier)[:max_images]


def select_image_positions(
    messages: List[Dict[str, Any]],
    policy: Optional[ContextPolicy] = None,
    max_images: int = 0,
) -> Tuple[set[int], set[Tuple[int, int]]]:
    """Return ``(kept_message_indices, kept_image_positions)`` after eviction, pinning, and hard cap."""
    active = policy if policy is not None else ContextPolicy()
    all_bearing = [
        i
        for i, m in enumerate(messages)
        if isinstance(m.get("content"), list)
        and any(isinstance(p, dict) and p.get("type") == "image" for p in m["content"])
    ]
    if not all_bearing:
        return set(), set()

    # 1. Collect pinned visual memory positions (initial observation + explicit pinned parts).
    init_pins: List[Tuple[int, int]] = []
    if active.pin_initial_images != "none":
        first_idx = all_bearing[0]
        first_imgs = [
            j
            for j, part in enumerate(messages[first_idx]["content"])
            if isinstance(part, dict) and part.get("type") == "image"
        ]
        if active.pin_initial_images == "all":
            init_pins = [(first_idx, j) for j in first_imgs]
        elif active.pin_initial_images == "head" and first_imgs:
            overview_js = [j for j in first_imgs if is_overview_camera_part(messages[first_idx]["content"][j])]
            init_pins = [(first_idx, j) for j in (overview_js or [first_imgs[0]])]

    explicit_pins: List[Tuple[int, int]] = [
        (i, j)
        for i in all_bearing
        for j, part in enumerate(messages[i]["content"])
        if isinstance(part, dict) and part.get("type") == "image" and part.get("pinned")
    ]
    pinned_ordered: List[Tuple[int, int]] = []
    seen_pins: set[Tuple[int, int]] = set()
    for pos in init_pins + explicit_pins:
        if pos not in seen_pins:
            pinned_ordered.append(pos)
            seen_pins.add(pos)
    # Prefix-stable retention: when capped, keep earliest pinned frames so earlier KV prefixes never mutate.
    if active.max_pinned_images > 0 and len(pinned_ordered) > active.max_pinned_images:
        pinned_ordered = pinned_ordered[: active.max_pinned_images]
    pinned_set = set(pinned_ordered)

    # 2. Apply monotonic block watermark eviction on the rolling window while preserving pinned positions.
    rolling_bearing = list(all_bearing)
    if active.max_image_messages > 0 and len(rolling_bearing) > active.max_image_messages:
        batch = min(max(1, int(active.image_evict_batch)), active.max_image_messages)
        evict = ((len(rolling_bearing) - active.max_image_messages + batch - 1) // batch) * batch
        rolling_bearing = rolling_bearing[evict:]
    rolling_set = set(rolling_bearing)

    window_positions = [
        (i, j)
        for i in all_bearing
        for j, part in enumerate(messages[i]["content"])
        if isinstance(part, dict)
        and part.get("type") == "image"
        and (i in rolling_set or (i, j) in pinned_set)
    ]

    # 3. Enforce hard max_images cap (e.g. 413 retry): latest turn > pinned frames > remaining recent frames.
    if max_images > 0 and len(window_positions) > max_images:
        latest_idx = all_bearing[-1]
        latest_pos = [pos for pos in window_positions if pos[0] == latest_idx]
        if len(latest_pos) >= max_images:
            selected = set(_select_from_latest(messages, latest_pos, pinned_set, max_images))
        else:
            rem = max_images - len(latest_pos)
            window_set = set(window_positions)
            other_pinned = [pos for pos in pinned_ordered if pos[0] != latest_idx and pos in window_set]
            kept_pinned = other_pinned[:rem]
            rem -= len(kept_pinned)
            other_rolling = [pos for pos in window_positions if pos[0] != latest_idx and pos not in pinned_set]
            kept_rolling = other_rolling[-rem:] if rem > 0 else []
            selected = set(latest_pos) | set(kept_pinned) | set(kept_rolling)
    else:
        selected = set(window_positions)

    keep_msgs = {i for i, _ in selected}
    return keep_msgs, selected


def count_effective_images(
    messages: List[Dict[str, Any]],
    policy: Optional[ContextPolicy] = None,
    max_images: int = 0,
) -> int:
    """Count images actually sent in a request after window eviction, pinning, and hard cap."""
    _, keep_images = select_image_positions(messages, policy, max_images)
    return len(keep_images)


def should_keep_reasoning(
    message: Dict[str, Any],
    index: int,
    last_user_idx: int,
    policy: ContextPolicy,
) -> bool:
    """Whether an assistant message should retain its ``reasoning_content`` field."""
    if not message.get("reasoning_content"):
        return False
    if policy.reasoning_history == "all":
        return True
    if policy.reasoning_history == "current_turn":
        return index > last_user_idx
    return False
