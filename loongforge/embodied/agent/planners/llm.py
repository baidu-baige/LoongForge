# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""OpenAI-compatible LLM client (chat-completions and responses APIs) with an image history window."""

from __future__ import annotations

import base64
import copy
import io
import logging
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

OMITTED_IMAGE = "[earlier image omitted]"
PIN_INITIAL_IMAGE_MODES = ("none", "head", "all")
_OVERVIEW_CAMERA_HINTS = ("head", "agentview", "overview", "global", "third_person")

# Recommended defaults for models compared on the RoboDojo Agent leaderboard.
# All fields remain overridable from the CLI or environment. Pass
# ``--api-style responses`` for gpt-6-astra when the gateway supports /v1/responses
# (which enables reasoning tokens alongside tool calls).
MODEL_PRESETS: Dict[str, Dict[str, Any]] = {
    "gpt-6-astra": {
        "model": "gpt-6-astra",
        "api_style": "chat",
        "reasoning_effort": "medium",
        "max_image_messages": 0,
    },
    "deepseek-v4.1-flash": {
        "model": "DeepSeek-V4.1-Flash",
        "api_style": "chat",
        "reasoning_effort": None,
        "max_image_messages": 0,
    },
}


def image_part(
    rgb: np.ndarray, frame: Optional[str] = None, *, camera: Optional[str] = None
) -> Dict[str, Any]:
    """An internal image content part; converted to a data URL only when sent."""
    part: Dict[str, Any] = {"type": "image", "image": rgb, "frame": frame}
    if camera is not None:
        part["camera"] = camera
    return part


def text_part(text: str) -> Dict[str, Any]:
    """A text content part."""
    return {"type": "text", "text": text}


def _image_data_url(rgb: np.ndarray, *, quality: int = 95) -> str:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb)).save(buffer, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def _cached_image_data_url(part: Dict[str, Any], *, quality: int = 95) -> str:
    rgb = part["image"]
    cache_key = (id(rgb), int(quality))
    cache = part.get("_data_url_cache")
    if isinstance(cache, dict) and cache_key in cache:
        return cache[cache_key]
    url = _image_data_url(rgb, quality=quality)
    if not isinstance(cache, dict):
        cache = {}
        part["_data_url_cache"] = cache
    cache[cache_key] = url
    return url


def _extract_cached_tokens(usage: Any) -> int:
    """Extract prompt/input cached token count across Chat Completions and Responses APIs."""
    if usage is None:
        return 0
    for attr in ("prompt_tokens_details", "input_tokens_details"):
        details = getattr(usage, attr, None)
        if details is None and isinstance(usage, dict):
            details = usage.get(attr)
        if details is not None:
            val = getattr(details, "cached_tokens", None)
            if val is None and isinstance(details, dict):
                val = details.get("cached_tokens")
            if val:
                return int(val)
    for attr in ("prompt_cache_hit_tokens", "cache_read_input_tokens"):
        val = getattr(usage, attr, None)
        if val is None and isinstance(usage, dict):
            val = usage.get(attr)
        if val:
            return int(val)
    return 0


def image_limit_in(error: str) -> int:
    """The per-request image limit an endpoint states when it refuses a request for carrying too many, else 0."""
    found = re.search(r"maximum number of images \((\d+)\)|(?:maximum allowed|max data-uri per request):\s*(\d+)", error, re.I)
    if not found:
        return 0
    return int(found.group(1) or found.group(2))


def is_payload_too_large(error: str) -> bool:
    """Whether an error indicates the request body or image count exceeded gateway limits without a number."""
    return bool(re.search(
        r"\b413\b|request body exceeds|payload too large|request entity too large|amount of images you provided exceeds",
        error,
        re.I,
    ))


def _normalize_pin_mode(mode: str) -> str:
    norm = str(mode or "none").lower()
    if norm not in PIN_INITIAL_IMAGE_MODES:
        raise ValueError(f"unsupported pin_initial_images {mode!r}; expected one of {PIN_INITIAL_IMAGE_MODES}")
    return norm


def _is_overview_camera(part: Dict[str, Any]) -> bool:
    camera = str(part.get("camera") or "").lower()
    if camera:
        return any(hint in camera for hint in _OVERVIEW_CAMERA_HINTS)
    frame = part.get("frame")
    return bool(frame) and any(hint in Path(str(frame)).name.lower() for hint in _OVERVIEW_CAMERA_HINTS)


def _selected_image_positions(
    messages: List[Dict[str, Any]],
    max_image_messages: int = 0,
    max_images: int = 0,
    *,
    image_evict_batch: int = 1,
    pin_initial_images: str = "none",
) -> Tuple[set[int], set[Tuple[int, int]]]:
    """Return ``(kept_message_indices, kept_image_positions)`` after window eviction, pinning, and cap."""
    pin_mode = _normalize_pin_mode(pin_initial_images)
    all_bearing = [
        i
        for i, m in enumerate(messages)
        if isinstance(m.get("content"), list)
        and any(isinstance(p, dict) and p.get("type") == "image" for p in m["content"])
    ]
    if not all_bearing:
        return set(), set()

    pinned: List[Tuple[int, int]] = []
    if pin_mode != "none":
        first_idx = all_bearing[0]
        first_imgs = [
            j for j, p in enumerate(messages[first_idx]["content"]) if isinstance(p, dict) and p.get("type") == "image"
        ]
        if pin_mode == "all":
            pinned = [(first_idx, j) for j in first_imgs]
        elif first_imgs:
            overview = [j for j in first_imgs if _is_overview_camera(messages[first_idx]["content"][j])]
            pinned = [(first_idx, j) for j in (overview or [first_imgs[0]])]
    pinned_set = set(pinned)

    rolling = list(all_bearing)
    if max_image_messages > 0 and len(rolling) > max_image_messages:
        batch = min(max(1, int(image_evict_batch)), max_image_messages)
        evict = ((len(rolling) - max_image_messages + batch - 1) // batch) * batch
        rolling = rolling[evict:]
    rolling_set = set(rolling)

    window_positions = [
        (i, j)
        for i in all_bearing
        for j, part in enumerate(messages[i]["content"])
        if isinstance(part, dict) and part.get("type") == "image" and (i in rolling_set or (i, j) in pinned_set)
    ]
    if max_images > 0 and len(window_positions) > max_images:
        latest_idx = all_bearing[-1]
        latest = [pos for pos in window_positions if pos[0] == latest_idx]
        if len(latest) >= max_images:
            overview_latest = [p for p in latest if _is_overview_camera(messages[p[0]]["content"][p[1]])]
            other_latest = [p for p in latest if p not in set(overview_latest)]
            selected = set((overview_latest + other_latest)[:max_images])
        else:
            rem = max_images - len(latest)
            kept_pinned = [p for p in pinned if p[0] != latest_idx][:rem]
            rem -= len(kept_pinned)
            other_rolling = [p for p in window_positions if p[0] != latest_idx and p not in pinned_set]
            selected = set(latest) | set(kept_pinned) | set(other_rolling[-rem:] if rem > 0 else [])
    else:
        selected = set(window_positions)
    return {i for i, _ in selected}, selected


def _count_effective_images(
    messages: List[Dict[str, Any]],
    max_image_messages: int = 0,
    max_images: int = 0,
    *,
    image_evict_batch: int = 1,
    pin_initial_images: str = "none",
) -> int:
    """Count images actually sent in a request after window eviction, pinning, and ``max_images`` cap."""
    _, keep_images = _selected_image_positions(
        messages,
        max_image_messages,
        max_images,
        image_evict_batch=image_evict_batch,
        pin_initial_images=pin_initial_images,
    )
    return len(keep_images)


def to_openai(
    messages: List[Dict[str, Any]],
    max_image_messages: int = 0,
    max_images: int = 0,
    *,
    image_evict_batch: int = 1,
    pin_initial_images: str = "none",
    reasoning_history: str = "all",
    image_jpeg_quality: int = 95,
) -> List[Dict[str, Any]]:
    """Convert internal messages for the API.

    When ``max_image_messages > 0``, at most ``max_image_messages`` image-bearing
    messages carry images and older ones become a short text placeholder.
    ``image_evict_batch`` (> 1) evicts oldest image-bearing messages in monotonic
    batches behind a chunk watermark (keeping ``[max - batch + 1, max]`` image
    messages) so intermediate turns preserve an immutable KV-cache prefix instead
    of mutating an earlier message on every step. ``max_images`` (0: no limit)
    enforces a hard cap on total images in the request.

    ``reasoning_history`` controls which assistant turns replay ``reasoning_content``:
    - ``"all"`` (default): replay all non-empty ``reasoning_content`` fields (safe for long-horizon reasoning & KV-prefix caching).
    - ``"current_turn"``: keep only assistant messages after the latest
      ``user`` message (preserving interleaved tool-call thinking while stripping
      stale CoT from earlier turns).
    - ``"none"``: strip all ``reasoning_content`` fields.
    """
    keep, keep_images = _selected_image_positions(
        messages,
        max_image_messages,
        max_images,
        image_evict_batch=image_evict_batch,
        pin_initial_images=pin_initial_images,
    )
    last_user_idx = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    out = []
    for index, message in enumerate(messages):
        if "reasoning_content" in message:
            keep_rc = bool(message["reasoning_content"]) and (
                reasoning_history == "all"
                or (reasoning_history == "current_turn" and index > last_user_idx)
            )
            if not keep_rc:
                message = {key: value for key, value in message.items() if key != "reasoning_content"}
        content = message.get("content")
        if not isinstance(content, list):
            out.append(message)
            continue
        parts = []
        for part_index, part in enumerate(content):
            if part.get("type") != "image":
                parts.append(part)
            elif index in keep and (index, part_index) in keep_images:
                url = _cached_image_data_url(part, quality=image_jpeg_quality)
                parts.append({"type": "image_url", "image_url": {"url": url}})
            else:
                parts.append(text_part(OMITTED_IMAGE))
        out.append({**message, "content": parts})
    return out


def to_responses_input(
    messages: List[Dict[str, Any]],
    max_image_messages: int = 0,
    max_images: int = 0,
    *,
    image_evict_batch: int = 1,
    pin_initial_images: str = "none",
    reasoning_history: str = "all",
    image_jpeg_quality: int = 95,
) -> Tuple[Optional[str], List[Dict[str, Any]]]:
    """Convert internal messages to OpenAI Responses API ``(instructions, input)``."""
    openai_messages = to_openai(
        messages,
        max_image_messages,
        max_images,
        image_evict_batch=image_evict_batch,
        pin_initial_images=pin_initial_images,
        reasoning_history=reasoning_history,
        image_jpeg_quality=image_jpeg_quality,
    )
    system_parts: List[str] = []
    items: List[Dict[str, Any]] = []
    for message in openai_messages:
        role = message.get("role")
        content = message.get("content")
        if role == "system":
            if isinstance(content, str) and content:
                system_parts.append(content)
            elif isinstance(content, list):
                system_parts.extend(p["text"] for p in content if p.get("type") == "text" and p.get("text"))
            continue
        if role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": message["tool_call_id"],
                    "output": content if isinstance(content, str) else str(content or ""),
                }
            )
            continue
        if role == "assistant":
            if isinstance(content, str) and content:
                items.append({"role": "assistant", "content": [{"type": "output_text", "text": content}]})
            for call in message.get("tool_calls") or []:
                fn = call.get("function", {})
                items.append(
                    {
                        "type": "function_call",
                        "call_id": call["id"],
                        "name": fn["name"],
                        "arguments": fn.get("arguments", "{}"),
                    }
                )
            continue
        if role == "user":
            if isinstance(content, str):
                items.append({"role": "user", "content": [{"type": "input_text", "text": content}]})
            elif isinstance(content, list):
                parts: List[Dict[str, Any]] = []
                for part in content:
                    kind = part.get("type")
                    if kind == "text":
                        parts.append({"type": "input_text", "text": part["text"]})
                    elif kind == "image_url":
                        url = part["image_url"]["url"] if isinstance(part["image_url"], dict) else part["image_url"]
                        parts.append({"type": "input_image", "image_url": url})
                items.append({"role": "user", "content": parts})
    instructions = "\n\n".join(system_parts) if system_parts else None
    return instructions, items


def to_responses_tools(tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert chat-completions tool schemas into Responses API function tool schemas."""
    out: List[Dict[str, Any]] = []
    for item in tools:
        fn = item.get("function", item)
        out.append(
            {
                "type": "function",
                "name": fn["name"],
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
            }
        )
    return out


def parse_responses_reply(response: Any) -> Tuple[Dict[str, Any], int, int]:
    """Normalize an OpenAI Responses API reply into ``(reply_dict, input_tokens, output_tokens)``."""
    text_parts: List[str] = []
    reasoning_parts: List[str] = []
    calls: List[Dict[str, Any]] = []
    for item in getattr(response, "output", None) or []:
        kind = getattr(item, "type", None) or (item.get("type") if isinstance(item, dict) else None)
        if kind == "message":
            blocks = getattr(item, "content", None) or (item.get("content") if isinstance(item, dict) else [])
            for block in blocks or []:
                btype = getattr(block, "type", None) or (block.get("type") if isinstance(block, dict) else None)
                if btype in ("output_text", "text"):
                    txt = getattr(block, "text", None) or (block.get("text") if isinstance(block, dict) else "")
                    if txt:
                        text_parts.append(txt)
        elif kind == "reasoning":
            summaries = getattr(item, "summary", None) or (item.get("summary") if isinstance(item, dict) else [])
            for summary in summaries or []:
                txt = getattr(summary, "text", None) or (summary.get("text") if isinstance(summary, dict) else "")
                if txt:
                    reasoning_parts.append(txt)
        elif kind == "function_call":
            call_id = getattr(item, "call_id", None) or (item.get("call_id") if isinstance(item, dict) else None)
            name = getattr(item, "name", None) or (item.get("name") if isinstance(item, dict) else "")
            args = getattr(item, "arguments", None) or (item.get("arguments") if isinstance(item, dict) else "{}")
            calls.append({"id": call_id or name, "name": name, "arguments": args})
    usage = getattr(response, "usage", None)
    in_tok = int(getattr(usage, "input_tokens", 0) or getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
    out_tok = int(getattr(usage, "output_tokens", 0) or getattr(usage, "completion_tokens", 0) or 0) if usage else 0
    reply = {
        "content": "\n".join(text_parts),
        "reasoning": "\n".join(reasoning_parts) if reasoning_parts else None,
        "tool_calls": calls,
    }
    return reply, in_tok, out_tok


def for_transcript(message: Dict[str, Any]) -> Dict[str, Any]:
    """A JSON-safe copy of an internal message, images replaced by their frame names."""
    message = copy.copy(message)
    if isinstance(message.get("content"), list):
        message["content"] = [
            {"type": "image", "frame": p.get("frame")} if p.get("type") == "image" else p for p in message["content"]
        ]
    return message


@dataclass
class Usage:
    """Token totals of one episode."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    calls: int = 0


@dataclass
class LLMConfig:
    """Endpoint and sampling settings."""

    model: str
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    api_style: str = "chat"  # "chat" (chat.completions) | "responses" (OpenAI Responses API)
    reasoning_effort: Optional[str] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    timeout_s: float = 600.0
    max_retries: int = 8
    max_image_messages: int = 0
    image_evict_batch: int = 1
    pin_initial_images: str = "none"
    reasoning_history: str = "all"
    image_jpeg_quality: int = 95
    extra_body: Dict[str, Any] = field(default_factory=dict)
    # Stream chat completions and assemble the reply locally. Needed for long generations
    # behind gateways that drop a connection with no bytes for ~90 s.
    stream: bool = False
    # Refuse replies produced by another model than the one asked for. Gateways sometimes route a
    # model name to a different model (fallback under load, remapping); the reply's ``model`` field
    # tells. The served name must start with the requested one (so dated variants pass).
    require_served_model: bool = False
    # How long to keep waiting (re-asking every ``substitution_poll_s``) for the right model to come back.
    substitution_wait_s: float = 0.0
    substitution_poll_s: float = 120.0


class LLMError(RuntimeError):
    """The endpoint failed after all retries."""


class ModelSubstituted(LLMError):
    """The endpoint answered with another model than the one requested."""


class LLMClient:
    """Thin wrapper around ``openai.OpenAI()`` supporting chat-completions and responses APIs."""

    max_images = 0  # images per request this endpoint takes, once it has said so (0: not known to be limited)

    def __init__(self, config: LLMConfig) -> None:
        from openai import OpenAI

        if config.api_style not in ("chat", "responses"):
            raise ValueError(f"unsupported api_style {config.api_style!r}; expected 'chat' or 'responses'")
        _normalize_pin_mode(config.pin_initial_images)
        self.config = config
        self.usage = Usage()
        self.served_model: Optional[str] = None  # the ``model`` field of the latest reply: who really answered
        self._client = OpenAI(
            base_url=config.base_url or os.environ.get("OPENAI_BASE_URL"),
            api_key=config.api_key or os.environ.get("OPENAI_API_KEY") or "EMPTY",
            timeout=config.timeout_s,
            max_retries=0,
        )

    def chat(self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """One completion; returns ``{"content", "reasoning", "tool_calls"}``."""
        send = self._chat_responses if self.config.api_style == "responses" else self._chat_completions
        try:
            return send(messages, tools)
        except LLMError as exc:
            # Some models/gateways refuse requests that carry too many images or exceed a body size cap.
            # Trim older images to a placeholder and retry, keeping the cap for subsequent turns.
            err_text = str(exc)
            sent_images = _count_effective_images(
                messages,
                self.config.max_image_messages,
                self.max_images,
                image_evict_batch=self.config.image_evict_batch,
                pin_initial_images=self.config.pin_initial_images,
            )
            limit = image_limit_in(err_text)
            if limit:
                if sent_images > 0 and limit >= sent_images:
                    limit = 0
            elif is_payload_too_large(err_text):
                if sent_images > 1:
                    limit = max(1, sent_images // 2)
            if not limit or limit == self.max_images:
                raise
            logger.warning(
                "endpoint image/payload limit hit (sent=%d); capping to %d images per request",
                sent_images,
                limit,
            )
            self.max_images = limit
            return send(messages, tools)

    def _check_served(self, served: Optional[str]) -> None:
        """Raise :class:`ModelSubstituted` when the reply names another model than the requested one."""
        if not served:
            return
        self.served_model = served
        if self.config.require_served_model and not str(served).lower().startswith(self.config.model.lower()):
            raise ModelSubstituted(f"asked for model {self.config.model!r} but the endpoint answered with {served!r}")

    def _call_with_retry(self, fn, request: Dict[str, Any]) -> Any:
        last: Optional[Exception] = None
        attempt = 0
        waited = 0.0
        while attempt <= self.config.max_retries:
            try:
                reply = fn(**request)
                if not isinstance(reply, dict):  # raw SDK response; streamed replies are checked while assembled
                    self._check_served(getattr(reply, "model", None))
                return reply
            except ModelSubstituted as exc:
                # Not an outage: the reply is discarded (never used, never counted) and the same request
                # is repeated until the right model answers or the waiting time is used up.
                if waited >= self.config.substitution_wait_s:
                    raise
                logger.warning("%s; asking again in %.0f s", exc, self.config.substitution_poll_s)
                time.sleep(self.config.substitution_poll_s)
                waited += self.config.substitution_poll_s
            except Exception as exc:  # network, 5xx, rate limits: retry with backoff
                if image_limit_in(str(exc)) or is_payload_too_large(str(exc)):  # the same request would be refused again; chat() trims it
                    raise LLMError(str(exc)) from exc
                status = getattr(exc, "status_code", None)
                if isinstance(status, int) and 400 <= status < 500 and status not in (408, 429):
                    raise LLMError(str(exc)) from exc
                last = exc
                logger.warning("LLM call failed (attempt %d): %s", attempt + 1, exc)
                if attempt < self.config.max_retries:
                    time.sleep(min(30.0, 2.0 * 2**attempt))
                attempt += 1
        raise LLMError(str(last)) from last

    def _chat_completions(
        self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        request: Dict[str, Any] = {
            "model": self.config.model,
            "messages": to_openai(
                messages,
                self.config.max_image_messages,
                self.max_images,
                image_evict_batch=self.config.image_evict_batch,
                pin_initial_images=self.config.pin_initial_images,
                reasoning_history=self.config.reasoning_history,
                image_jpeg_quality=self.config.image_jpeg_quality,
            ),
        }
        if tools:
            request["tools"] = tools
        if self.config.temperature is not None:
            request["temperature"] = self.config.temperature
        if self.config.max_tokens is not None:
            request["max_tokens"] = self.config.max_tokens
        extra_body = dict(self.config.extra_body)
        if self.config.reasoning_effort and "reasoning_effort" not in extra_body:
            extra_body["reasoning_effort"] = self.config.reasoning_effort
        if extra_body:
            request["extra_body"] = extra_body
        if self.config.stream or os.environ.get("LOONGFORGE_LLM_STREAM") == "1":
            return self._call_with_retry(self._stream_chat_completion, request)
        response = self._call_with_retry(self._client.chat.completions.create, request)
        self.usage.calls += 1
        if response.usage is not None:
            self.usage.prompt_tokens += response.usage.prompt_tokens or 0
            self.usage.completion_tokens += response.usage.completion_tokens or 0
            self.usage.cached_tokens += _extract_cached_tokens(response.usage)
        message = response.choices[0].message
        calls = [
            {"id": call.id, "name": call.function.name, "arguments": call.function.arguments}
            for call in (message.tool_calls or [])
        ]
        reasoning = getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None)
        reply = {"content": message.content or "", "reasoning": reasoning, "tool_calls": calls}
        if reasoning:
            reply["reasoning_content"] = reasoning
        return reply

    def _stream_chat_completion(self, **request: Any) -> Dict[str, Any]:
        """One streamed chat completion, assembled into the same reply dict as the non-streamed path."""
        stream = self._client.chat.completions.create(
            **request, stream=True, stream_options={"include_usage": True}
        )
        content: List[str] = []
        reasoning: List[str] = []
        calls: Dict[int, Dict[str, str]] = {}
        usage = None
        for chunk in stream:
            self._check_served(getattr(chunk, "model", None))
            usage = chunk.usage or usage
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta.content:
                content.append(delta.content)
            thought = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
            if isinstance(thought, str):
                reasoning.append(thought)
            for call in delta.tool_calls or []:
                slot = calls.setdefault(call.index, {"id": "", "name": "", "arguments": ""})
                slot["id"] = call.id or slot["id"]
                if call.function is not None:
                    slot["name"] = call.function.name or slot["name"]
                    slot["arguments"] += call.function.arguments or ""
        self.usage.calls += 1
        if usage is not None:
            self.usage.prompt_tokens += usage.prompt_tokens or 0
            self.usage.completion_tokens += usage.completion_tokens or 0
            self.usage.cached_tokens += _extract_cached_tokens(usage)
        reasoning_text = "".join(reasoning) or None
        reply = {
            "content": "".join(content),
            "reasoning": reasoning_text,
            "tool_calls": [calls[index] for index in sorted(calls)],
        }
        if reasoning_text:
            reply["reasoning_content"] = reasoning_text
        return reply

    def _chat_responses(
        self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        instructions, input_items = to_responses_input(
            messages,
            self.config.max_image_messages,
            self.max_images,
            image_evict_batch=self.config.image_evict_batch,
            pin_initial_images=self.config.pin_initial_images,
            reasoning_history=self.config.reasoning_history,
            image_jpeg_quality=self.config.image_jpeg_quality,
        )
        request: Dict[str, Any] = {"model": self.config.model, "input": input_items}
        if instructions:
            request["instructions"] = instructions
        if tools:
            request["tools"] = to_responses_tools(tools)
        if self.config.temperature is not None:
            request["temperature"] = self.config.temperature
        if self.config.max_tokens is not None:
            request["max_output_tokens"] = self.config.max_tokens
        effort = self.config.reasoning_effort or self.config.extra_body.get("reasoning_effort")
        if effort:
            reasoning_cfg = {"effort": effort}
            summary_mode = os.environ.get("LOONGFORGE_REASONING_SUMMARY")
            if summary_mode:
                reasoning_cfg["summary"] = summary_mode
            request["reasoning"] = reasoning_cfg
        extra_body = {k: v for k, v in self.config.extra_body.items() if k != "reasoning_effort"}
        if extra_body:
            request["extra_body"] = extra_body
        response = self._call_with_retry(self._client.responses.create, request)
        self.usage.calls += 1
        reply, in_tok, out_tok = parse_responses_reply(response)
        self.usage.prompt_tokens += in_tok
        self.usage.completion_tokens += out_tok
        self.usage.cached_tokens += _extract_cached_tokens(getattr(response, "usage", None))
        return reply
