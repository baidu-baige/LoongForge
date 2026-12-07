# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""OpenAI-compatible LLM client (chat-completions and responses APIs) with an image history window."""

from __future__ import annotations

import base64
import copy
import io
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

OMITTED_IMAGE = "[earlier image omitted]"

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


def image_part(rgb: np.ndarray, frame: Optional[str] = None) -> Dict[str, Any]:
    """An internal image content part; converted to a data URL only when sent."""
    return {"type": "image", "image": rgb, "frame": frame}


def text_part(text: str) -> Dict[str, Any]:
    """A text content part."""
    return {"type": "text", "text": text}


def _image_data_url(rgb: np.ndarray) -> str:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb)).save(buffer, format="JPEG", quality=95)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def to_openai(messages: List[Dict[str, Any]], max_image_messages: int = 0) -> List[Dict[str, Any]]:
    """Convert internal messages for the API.

    Only the images of the last ``max_image_messages`` image-bearing messages are
    sent (0 sends all); older ones become a short text placeholder so the
    request size stays bounded on long episodes.
    """
    bearing = [
        i
        for i, m in enumerate(messages)
        if isinstance(m.get("content"), list) and any(p.get("type") == "image" for p in m["content"])
    ]
    keep = set(bearing if max_image_messages <= 0 else bearing[-max_image_messages:])
    out = []
    for index, message in enumerate(messages):
        if "reasoning_content" in message and not message["reasoning_content"]:
            message = {key: value for key, value in message.items() if key != "reasoning_content"}
        content = message.get("content")
        if not isinstance(content, list):
            out.append(message)
            continue
        parts = []
        for part in content:
            if part.get("type") != "image":
                parts.append(part)
            elif index in keep:
                parts.append({"type": "image_url", "image_url": {"url": _image_data_url(part["image"])}})
            else:
                parts.append(text_part(OMITTED_IMAGE))
        out.append({**message, "content": parts})
    return out


def to_responses_input(
    messages: List[Dict[str, Any]], max_image_messages: int = 0
) -> Tuple[Optional[str], List[Dict[str, Any]]]:
    """Convert internal messages to OpenAI Responses API ``(instructions, input)``."""
    openai_messages = to_openai(messages, max_image_messages)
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
    max_retries: int = 3
    max_image_messages: int = 0
    extra_body: Dict[str, Any] = field(default_factory=dict)


class LLMError(RuntimeError):
    """The endpoint failed after all retries."""


class LLMClient:
    """Thin wrapper around ``openai.OpenAI()`` supporting chat-completions and responses APIs."""

    def __init__(self, config: LLMConfig) -> None:
        from openai import OpenAI

        if config.api_style not in ("chat", "responses"):
            raise ValueError(f"unsupported api_style {config.api_style!r}; expected 'chat' or 'responses'")
        self.config = config
        self.usage = Usage()
        self._client = OpenAI(
            base_url=config.base_url or os.environ.get("OPENAI_BASE_URL"),
            api_key=config.api_key or os.environ.get("OPENAI_API_KEY") or "EMPTY",
            timeout=config.timeout_s,
            max_retries=0,
        )

    def chat(self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """One completion, with optional ``reasoning_content`` for Chat Completions replay."""
        if self.config.api_style == "responses":
            return self._chat_responses(messages, tools)
        return self._chat_completions(messages, tools)

    def _call_with_retry(self, fn, request: Dict[str, Any]) -> Any:
        last: Optional[Exception] = None
        for attempt in range(self.config.max_retries + 1):
            try:
                return fn(**request)
            except Exception as exc:  # network, 5xx, rate limits: retry with backoff
                last = exc
                logger.warning("LLM call failed (attempt %d): %s", attempt + 1, exc)
                time.sleep(min(30.0, 2.0 * 2**attempt))
        raise LLMError(str(last)) from last

    def _chat_completions(
        self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        request: Dict[str, Any] = {
            "model": self.config.model,
            "messages": to_openai(messages, self.config.max_image_messages),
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
        if os.environ.get("LOONGFORGE_LLM_STREAM") == "1":
            return self._call_with_retry(self._stream_chat_completions, request)
        response = self._call_with_retry(self._client.chat.completions.create, request)
        self.usage.calls += 1
        if response.usage is not None:
            self.usage.prompt_tokens += response.usage.prompt_tokens or 0
            self.usage.completion_tokens += response.usage.completion_tokens or 0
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

    def _stream_chat_completions(self, **request: Any) -> Dict[str, Any]:
        req = dict(request)
        req["stream"] = True
        stream = self._client.chat.completions.create(**req)
        content_parts: List[str] = []
        reasoning_parts: List[str] = []
        tc_map: Dict[int, Dict[str, str]] = {}
        prompt_toks = 0
        comp_toks = 0
        for chunk in stream:
            usage = getattr(chunk, "usage", None)
            if usage is not None:
                prompt_toks = getattr(usage, "prompt_tokens", 0) or prompt_toks
                comp_toks = getattr(usage, "completion_tokens", 0) or comp_toks
            choices = getattr(chunk, "choices", None)
            if not choices:
                continue
            delta = getattr(choices[0], "delta", None)
            if delta is None:
                continue
            if getattr(delta, "content", None):
                content_parts.append(delta.content)
            rc = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
            if rc:
                reasoning_parts.append(rc)
            for tc in getattr(delta, "tool_calls", None) or []:
                idx = tc.index if tc.index is not None else 0
                entry = tc_map.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                if getattr(tc, "id", None):
                    entry["id"] = tc.id
                fn = getattr(tc, "function", None)
                if fn is not None:
                    if getattr(fn, "name", None):
                        entry["name"] += fn.name
                    if getattr(fn, "arguments", None):
                        entry["arguments"] += fn.arguments
        self.usage.calls += 1
        self.usage.prompt_tokens += prompt_toks
        self.usage.completion_tokens += comp_toks
        calls = [tc_map[k] for k in sorted(tc_map)]
        reasoning = "".join(reasoning_parts) or None
        reply: Dict[str, Any] = {"content": "".join(content_parts), "reasoning": reasoning, "tool_calls": calls}
        if reasoning:
            reply["reasoning_content"] = reasoning
        return reply

    def _chat_responses(
        self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        instructions, input_items = to_responses_input(messages, self.config.max_image_messages)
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
            request["reasoning"] = {"effort": effort}
        extra_body = {k: v for k, v in self.config.extra_body.items() if k != "reasoning_effort"}
        if extra_body:
            request["extra_body"] = extra_body
        response = self._call_with_retry(self._client.responses.create, request)
        self.usage.calls += 1
        reply, in_tok, out_tok = parse_responses_reply(response)
        self.usage.prompt_tokens += in_tok
        self.usage.completion_tokens += out_tok
        return reply
