# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Modified from LLaMA-Factory (https://github.com/hiyouga/LLaMA-Factory).
# Copyright 2024 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the License);
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an AS IS BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Chat templates"""

import importlib.resources as resources
import json
import logging
import re
from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Type,
    Dict,
    Any,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

from loongforge.utils.constants import DataRoles
from .mm_plugin import MMPlugin, Qwen2VLPlugin, Qwen3VLPlugin
from .kimi_plugin import KimiPlugin
from .minicpm_v_4_6_plugin import MiniCPMV46Plugin


logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    from loongforge.tokenizer import AutoTokenizerFromHF


SlotsType = Sequence[Union[str, Set[str], Dict[str, str]]]


@dataclass
class Formatter(ABC):
    """Base class of all formatters."""

    slots: SlotsType = field(default_factory=list)

    @abstractmethod
    def apply(self, **kwargs) -> SlotsType:
        """Apply the formatter to the given arguments"""
        raise NotImplementedError


@dataclass
class EmptyFormatter(Formatter):
    """An empty formatter that does nothing"""

    def __post_init__(self):
        has_placeholder = False
        for slot in filter(lambda s: isinstance(s, str), self.slots):
            if re.search(r"\{\{[a-zA-Z_][a-zA-Z0-9_]*\}\}", slot):
                has_placeholder = True

        if has_placeholder:
            raise ValueError("Empty formatter should not contain any placeholder.")

    def apply(self, **kwargs) -> SlotsType:
        """Apply the formatter to the given arguments"""
        return self.slots


@dataclass
class StringFormatter(Formatter):
    """String formatter"""

    def __post_init__(self):
        has_placeholder = False
        for slot in filter(lambda s: isinstance(s, str), self.slots):
            if re.search(r"\{\{[a-zA-Z_][a-zA-Z0-9_]*\}\}", slot):
                has_placeholder = True

        if not has_placeholder:
            raise ValueError("A placeholder is required in the string formatter.")

    def apply(self, **kwargs) -> SlotsType:
        """Apply the formatter to the given arguments"""
        elements = []
        for slot in self.slots:
            if isinstance(slot, str):
                for name, value in kwargs.items():
                    if not isinstance(value, str):
                        raise RuntimeError("Expected a string, got {}".format(value))

                    slot = slot.replace("{{" + name + "}}", value, 1)
                elements.append(slot)
            elif isinstance(slot, (dict, set)):
                elements.append(slot)
            else:
                raise RuntimeError(
                    "Input must be string, set[str] or dict[str, str], got {}".format(
                        type(slot)
                    )
                )

        return elements


@dataclass
class ChatTemplate:
    """ChatTemplate class."""

    format_user: Optional[Formatter] = None
    format_assistant: Optional[Formatter] = None
    format_system: Optional[Formatter] = None
    format_separator: Optional[Formatter] = None
    format_prefix: Optional[Formatter] = None
    default_system: str = ""
    stop_words: List[str] = field(default_factory=list)
    efficient_eos: bool = False
    replace_eos: bool = False
    mm_plugin: Optional[MMPlugin] = None

    def __post_init__(self):
        if self.format_user is None:
            self.format_user = StringFormatter(slots=["{{content}}"])

        # if efficient_eos=true, we will not add eos_token among the multiple turns,
        # and it will be added in the end of the last response.
        eos_slots = [] if self.efficient_eos else [{"eos_token"}]
        if self.format_assistant is None:
            self.format_assistant = StringFormatter(slots=["{{content}}"] + eos_slots)

        if self.format_system is None:
            self.format_system = StringFormatter(slots=["{{content}}"])

        if self.format_separator is None:
            self.format_separator = EmptyFormatter()

        if self.format_prefix is None:
            self.format_prefix = EmptyFormatter()

    def encode_multiturn(
        self,
        tokenizer: "AutoTokenizerFromHF",
        messages: Sequence[Dict[str, str]],
        system: Optional[str] = None,
    ) -> List[Tuple[List[int], List[int]]]:
        """
        Returns multiple pairs of token ids representing prompts and responses respectively.
        """
        encoded_messages = self._encode(tokenizer, messages, system)
        return [
            (encoded_messages[i], encoded_messages[i + 1])
            for i in range(0, len(encoded_messages), 2)
        ]

    def encode_oneturn(
        self,
        tokenizer: "AutoTokenizerFromHF",
        messages: Sequence[Dict[str, str]],
        system: Optional[str] = None,
    ) -> Tuple[List[int], List[int]]:
        """
        Returns a single pair of token ids representing prompt and response respectively.
        """
        encoded_messages = self._encode(tokenizer, messages, system)
        prompt_ids = []
        for encoded_ids in encoded_messages[:-1]:
            prompt_ids += encoded_ids

        answer_ids = encoded_messages[-1]
        return prompt_ids, answer_ids

    def encode_openai(
        self,
        tokenizer: "AutoTokenizerFromHF",
        messages: Sequence[Dict[str, Any]],
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        train_on_prompt: bool = False,
        history_mask_loss: bool = False,
        ignore_index: int = -100,
        max_length: Optional[int] = None,
    ) -> Tuple[List[int], List[int], List[int], int]:
        """Encode OpenAI-style messages. Only HFChatTemplate supports this."""
        raise NotImplementedError(
            "OpenAI-style SFT data requires an HFChatTemplate registered for "
            "the target model, usually selected by a model-specific `*-hf` "
            "chat template name."
        )

    def _encode(
        self,
        tokenizer: "AutoTokenizerFromHF",
        messages: Sequence[Dict[str, str]],
        system: Optional[str],
    ) -> List[List[int]]:
        """
        Encodes formatted inputs to pairs of token ids.
        Turn 0: prefix + system + query     resp
        Turn t: sep + query                 resp
        """
        system = system or self.default_system
        encoded_messages = []
        for i, message in enumerate(messages):
            elements = []

            if i == 0:
                elements += self.format_prefix.apply()
                if system:
                    elements += self.format_system.apply(content=system)

            elif i > 0 and i % 2 == 0:
                elements += self.format_separator.apply()

            if message["role"] == DataRoles.USER:
                elements += self.format_user.apply(
                    content=message["content"], idx=str(i // 2)
                )
            elif message["role"] == DataRoles.ASSISTANT:
                elements += self.format_assistant.apply(content=message["content"])
            else:
                raise NotImplementedError("Unexpected role: {}".format(message["role"]))

            encoded_messages.append(self._convert_elements_to_ids(tokenizer, elements))

        return encoded_messages

    def _convert_elements_to_ids(
        self,
        tokenizer: "AutoTokenizerFromHF",
        elements: "SlotsType",
    ) -> List[int]:
        """
        Converts elements to token ids.
        """
        token_ids = []
        for elem in elements:
            if isinstance(elem, str):
                if len(elem) != 0:
                    token_ids += tokenizer.tokenize(elem, add_special_tokens=False)

            elif isinstance(elem, dict):
                token_ids += [tokenizer.convert_tokens_to_ids(elem.get("token"))]

            elif isinstance(elem, set):
                if "bos_token" in elem and tokenizer.bos is not None:
                    token_ids += [tokenizer.bos]

                elif "eos_token" in elem and tokenizer.eos is not None:
                    token_ids += [tokenizer.eos]

            else:
                raise ValueError(
                    "Input must be string, set[str] or dict[str, str], got {}".format(
                        type(elem)
                    )
                )

        return token_ids

    @classmethod
    def from_name(cls, name: str) -> "ChatTemplate":
        """build template."""
        return MAPPING_NAME_TO_TEMPLATE.get(name, None)


def load_chat_template_kwargs(raw_kwargs: Optional[str]) -> Dict[str, Any]:
    """Load HF chat template kwargs from a JSON object string or JSON file path."""
    if raw_kwargs is None:
        return {}

    kwargs_text = raw_kwargs
    if not kwargs_text.lstrip().startswith("{"):
        kwargs_path = Path(kwargs_text)
        if kwargs_path.is_file():
            kwargs_text = kwargs_path.read_text(encoding="utf-8")

    chat_template_kwargs = json.loads(kwargs_text)
    if not isinstance(chat_template_kwargs, dict):
        raise ValueError("chat_template_kwargs must be a JSON object")
    return chat_template_kwargs


@dataclass
class HFChatTemplate(ChatTemplate):
    """Chat template backed by HuggingFace tokenizer.apply_chat_template."""

    chat_template: Optional[str] = None
    chat_template_kwargs: Dict[str, Any] = field(default_factory=dict)

    def _encode(
        self,
        tokenizer: "AutoTokenizerFromHF",
        messages: Sequence[Dict[str, str]],
        system: Optional[str],
    ) -> List[List[int]]:
        """Reject legacy prompt/response encoding for HF Jinja templates."""
        raise NotImplementedError(
            "HFChatTemplate only supports OpenAI-style `messages` data through "
            "encode_openai(). Use an OpenAI chat-completions dataset format "
            "with a registered model-specific `*-hf` chat template."
        )

    @staticmethod
    def _require_generation_template(chat_template: Optional[str]) -> str:
        """Return a template that contains HF generation blocks, or fail fast."""
        if chat_template is None:
            raise ValueError("HFChatTemplate does not provide a chat_template.")
        has_start = re.search(r"{%-?\s*generation\s*-?%}", chat_template)
        has_end = re.search(r"{%-?\s*endgeneration\s*-?%}", chat_template)
        if has_start and has_end:
            return chat_template
        raise ValueError(
            "HF chat_template must contain paired `{% generation %}` / "
            "`{% endgeneration %}` blocks for OpenAI-style assistant loss masks. "
            "Use a registered model-specific `*-hf` training template."
        )

    @staticmethod
    def _as_list(value) -> List[int]:
        """Normalize tokenizer outputs to a flat Python list of token ids."""
        if hasattr(value, "tolist"):
            value = value.tolist()
        if value and isinstance(value[0], list):
            return list(value[0])
        return list(value)

    def _tokenize(
        self,
        tokenizer: "AutoTokenizerFromHF",
        messages: Sequence[Dict[str, Any]],
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        add_generation_prompt: bool = False,
    ) -> List[int]:
        """Tokenize chat messages with the tokenizer's HF chat template path."""
        hf_tokenizer = tokenizer.hf_tokenizer()
        kwargs = dict(self.chat_template_kwargs)
        if tools:
            kwargs["tools"] = tools
        kwargs.update(
            {
                "tokenize": True,
                "return_dict": False,
                "add_generation_prompt": add_generation_prompt,
            }
        )

        rendered = hf_tokenizer.apply_chat_template(
            list(messages),
            chat_template=self.chat_template,
            **kwargs,
        )
        return self._as_list(rendered)

    @staticmethod
    def _encode_text(hf_tokenizer, text: str) -> List[int]:
        """Encode already-rendered chat text without adding special tokens."""
        if not text:
            return []
        return list(hf_tokenizer.encode(text, add_special_tokens=False))

    @staticmethod
    def _prepare_tools_for_render(
        hf_tokenizer,
        tools: Optional[Sequence[Dict[str, Any]]],
        kwargs: Dict[str, Any],
    ) -> Tuple[Optional[List[Dict[str, Any]]], Dict[str, Any]]:
        """Prepare tools for direct Jinja rendering outside apply_chat_template."""
        if not tools:
            return None, kwargs

        tools = list(tools)
        apply_chat_template = hf_tokenizer.apply_chat_template
        if hasattr(apply_chat_template, "__func__"):
            apply_chat_template = apply_chat_template.__func__
        apply_globals = getattr(apply_chat_template, "__globals__", {})
        deep_sort_dict = apply_globals.get("deep_sort_dict")
        encode_tools_to_typescript_style = apply_globals.get(
            "encode_tools_to_typescript_style"
        )

        if deep_sort_dict is not None:
            tools = deep_sort_dict(tools)

        if (
            "tools_ts_str" not in kwargs
            and encode_tools_to_typescript_style is not None
        ):
            try:
                kwargs["tools_ts_str"] = encode_tools_to_typescript_style(tools)
            except Exception as exc:
                logger.warning(
                    "Failed to render tools_ts_str with HF tokenizer helper; "
                    "falling back to raw tools for chat template rendering: %s",
                    exc,
                )

        return tools, kwargs

    def _render_with_generation_indices(
        self,
        tokenizer: "AutoTokenizerFromHF",
        messages: Sequence[Dict[str, Any]],
        tools: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Tuple[str, List[Tuple[int, int]]]:
        """Render chat text and return assistant generation character ranges."""
        from transformers.utils.chat_template_utils import render_jinja_template

        hf_tokenizer = tokenizer.hf_tokenizer()
        chat_template = self._require_generation_template(self.chat_template)

        kwargs = dict(self.chat_template_kwargs)
        documents = kwargs.get("documents")
        tools, kwargs = self._prepare_tools_for_render(hf_tokenizer, tools, kwargs)
        render_kwargs = {**hf_tokenizer.special_tokens_map, **kwargs}
        render_kwargs.update(
            {
                "conversations": [list(messages)],
                "tools": tools,
                "documents": documents,
                "chat_template": chat_template,
                "return_assistant_tokens_mask": True,
                "continue_final_message": False,
                "add_generation_prompt": False,
            }
        )
        rendered_chats, generation_indices = render_jinja_template(**render_kwargs)
        return rendered_chats[0], generation_indices[0]

    @staticmethod
    def _offsets_from_tokenizer(
        hf_tokenizer,
        text: str,
        input_ids: List[int],
    ) -> Optional[List[Tuple[int, int]]]:
        """Return token character offsets using fast offsets or decode offsets."""
        try:
            encoded = hf_tokenizer(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
            encoded_ids = encoded.get("input_ids")
            offsets = encoded.get("offset_mapping")
            if encoded_ids == input_ids and offsets is not None:
                return [(int(start), int(end)) for start, end in offsets]
        except (NotImplementedError, TypeError, ValueError):
            pass

        model = getattr(hf_tokenizer, "model", None)
        if hasattr(model, "decode_with_offsets"):
            decoded_text, offsets = model.decode_with_offsets(input_ids)
            if decoded_text == text and len(offsets) == len(input_ids):
                starts = [int(offset) for offset in offsets]
                ends = starts[1:] + [len(text)]
                return list(zip(starts, ends))

        return None

    @staticmethod
    def _span_mask_from_offsets(
        offsets: List[Tuple[int, int]],
        generation_ranges: List[Tuple[int, int]],
    ) -> List[int]:
        """Convert generation character ranges into a per-token assistant mask."""
        mask: List[int] = []
        range_index = 0

        for token_start, token_end in offsets:
            while (
                range_index < len(generation_ranges)
                and generation_ranges[range_index][1] <= token_start
            ):
                range_index += 1

            if range_index >= len(generation_ranges):
                mask.append(0)
                continue

            range_start, range_end = generation_ranges[range_index]
            overlaps = token_start < range_end and token_end > range_start
            if not overlaps:
                mask.append(0)
                continue

            if token_start < range_start or token_end > range_end:
                raise ValueError(
                    "HuggingFace generation boundary splits a token. "
                    "Move `{% generation %}` boundaries to tokenizer boundaries."
                )
            mask.append(1)

        return mask

    def _chunk_tokenize_mask(
        self,
        hf_tokenizer,
        text: str,
        input_ids: List[int],
        generation_ranges: List[Tuple[int, int]],
    ) -> Optional[List[int]]:
        """Fallback mask builder that tokenizes generation/non-generation chunks."""
        boundaries = sorted(
            {0, len(text)}
            | {boundary for span in generation_ranges for boundary in span}
        )
        chunk_ids: List[int] = []
        chunk_mask: List[int] = []

        for start, end in zip(boundaries, boundaries[1:]):
            chunk = text[start:end]
            token_ids = self._encode_text(hf_tokenizer, chunk)
            in_generation = any(
                range_start <= start and end <= range_end
                for range_start, range_end in generation_ranges
            )
            chunk_ids.extend(token_ids)
            chunk_mask.extend([1 if in_generation else 0] * len(token_ids))

        if chunk_ids == input_ids:
            return chunk_mask
        return None

    def _assistant_mask_from_generation_ranges(
        self,
        hf_tokenizer,
        text: str,
        input_ids: List[int],
        generation_ranges: List[Tuple[int, int]],
    ) -> List[int]:
        """Align assistant generation character ranges to input token positions."""
        offsets = self._offsets_from_tokenizer(hf_tokenizer, text, input_ids)
        if offsets is not None:
            return self._span_mask_from_offsets(offsets, generation_ranges)

        chunk_mask = self._chunk_tokenize_mask(
            hf_tokenizer=hf_tokenizer,
            text=text,
            input_ids=input_ids,
            generation_ranges=generation_ranges,
        )
        if chunk_mask is not None:
            return chunk_mask

        raise ValueError(
            "Unable to align HuggingFace generation ranges to token positions. "
            "Use a fast tokenizer with offsets, a tokenizer exposing decode_with_offsets, "
            "or place `{% generation %}` boundaries exactly on tokenizer boundaries."
        )

    @staticmethod
    def _message_loss_mask_to_bool(value: Any) -> bool:
        """Parse an assistant message loss_mask value.

        ``1``/``true``/``yes`` means this assistant turn contributes loss;
        ``0``/``false``/``no`` means this assistant turn is masked out.
        """
        if isinstance(value, bool):
            return value
        if isinstance(value, int) and value in (0, 1):
            return bool(value)
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in ("1", "true", "yes"):
                return True
            if normalized in ("0", "false", "no"):
                return False

        raise ValueError(
            "message loss_mask must be one of 0/1, true/false, or yes/no; "
            f"got {value!r}"
        )

    @classmethod
    def _assistant_loss_flags_from_messages(
        cls,
        messages: Sequence[Dict[str, Any]],
    ) -> Tuple[List[bool], bool]:
        """Return assistant turn loss flags and whether any assistant flag was explicit.

        Input files may include a ``loss_mask`` field on every message for a
        uniform schema. Only assistant messages map to HuggingFace generation
        ranges, so non-assistant ``loss_mask`` fields are ignored. Assistant
        messages without ``loss_mask`` keep the previous behavior and train on
        that turn.
        """
        assistant_loss_flags: List[bool] = []
        has_explicit_assistant_loss_mask = False

        for message in messages:
            role = message.get("role")
            has_loss_mask = "loss_mask" in message

            if role == DataRoles.ASSISTANT:
                if has_loss_mask:
                    has_explicit_assistant_loss_mask = True
                    assistant_loss_flags.append(
                        cls._message_loss_mask_to_bool(message["loss_mask"])
                    )
                else:
                    assistant_loss_flags.append(True)

        return assistant_loss_flags, has_explicit_assistant_loss_mask

    def _tokenize_with_generation_indices(
        self,
        tokenizer: "AutoTokenizerFromHF",
        messages: Sequence[Dict[str, Any]],
        tools: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Tuple[List[int], List[int], bool]:
        """Render OpenAI chat messages and build assistant-token masks."""
        hf_tokenizer = tokenizer.hf_tokenizer()
        rendered, generation_ranges = self._render_with_generation_indices(
            tokenizer=tokenizer,
            messages=messages,
            tools=tools,
        )
        assistant_loss_flags, has_explicit_loss_mask = (
            self._assistant_loss_flags_from_messages(messages)
        )
        if has_explicit_loss_mask:
            if len(assistant_loss_flags) != len(generation_ranges):
                raise ValueError(
                    "assistant loss_mask count does not match HuggingFace "
                    "generation ranges: "
                    f"{len(assistant_loss_flags)} assistant messages vs "
                    f"{len(generation_ranges)} generation ranges"
                )
            generation_ranges = [
                span
                for span, keep_loss in zip(generation_ranges, assistant_loss_flags)
                if keep_loss
            ]

        input_ids = self._encode_text(hf_tokenizer, rendered)
        assistant_masks = self._assistant_mask_from_generation_ranges(
            hf_tokenizer=hf_tokenizer,
            text=rendered,
            input_ids=input_ids,
            generation_ranges=generation_ranges,
        )
        return input_ids, assistant_masks, has_explicit_loss_mask

    @staticmethod
    def _mask_to_final_span(mask: List[int]) -> List[int]:
        """Keep only the final contiguous trainable assistant span."""
        last_start = None
        last_end = None
        index = 0
        while index < len(mask):
            if mask[index]:
                start = index
                while index < len(mask) and mask[index]:
                    index += 1
                last_start, last_end = start, index
            else:
                index += 1

        final_mask = [0] * len(mask)
        if last_start is not None:
            final_mask[last_start:last_end] = [1] * (last_end - last_start)
        return final_mask

    @staticmethod
    def _truncate_to_assistant_boundary(
        input_ids: List[int],
        assistant_masks: List[int],
        max_length: Optional[int],
    ) -> Tuple[List[int], List[int]]:
        """Keep a prefix whose final token is inside assistant generation."""
        if len(input_ids) != len(assistant_masks):
            raise ValueError(
                "assistant mask length must match input_ids length, got "
                f"{len(assistant_masks)} vs {len(input_ids)}"
            )
        if max_length is None or len(input_ids) <= max_length:
            return input_ids, assistant_masks
        if max_length <= 0:
            return [], []

        end = max_length
        if assistant_masks[end - 1]:
            return input_ids[:end], assistant_masks[:end]

        # If the nominal boundary is in source/user/tool text, roll back to the
        # previous assistant token so the kept sample ends at a trainable answer.
        boundary = end - 1
        while boundary >= 0 and not assistant_masks[boundary]:
            boundary -= 1

        if boundary < 0:
            return [], []

        end = boundary + 1
        return input_ids[:end], assistant_masks[:end]

    @classmethod
    def _build_labels_from_assistant_mask(
        cls,
        input_ids: List[int],
        assistant_masks: List[int],
        ignore_index: int,
        history_mask_loss: bool,
    ) -> Tuple[List[int], List[int]]:
        """Build labels and loss mask from the assistant-token mask."""
        if len(input_ids) != len(assistant_masks):
            raise ValueError(
                "assistant mask length must match input_ids length, got "
                f"{len(assistant_masks)} vs {len(input_ids)}"
            )

        loss_mask = [1 if mask else 0 for mask in assistant_masks]
        if history_mask_loss:
            loss_mask = cls._mask_to_final_span(loss_mask)
        labels = [
            token_id if mask else ignore_index
            for token_id, mask in zip(input_ids, loss_mask)
        ]
        return labels, loss_mask

    def encode_openai(
        self,
        tokenizer: "AutoTokenizerFromHF",
        messages: Sequence[Dict[str, Any]],
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        train_on_prompt: bool = False,
        history_mask_loss: bool = False,
        ignore_index: int = -100,
        max_length: Optional[int] = None,
    ) -> Tuple[List[int], List[int], List[int], int]:
        """Encode OpenAI-style chat data into input ids, labels, and loss mask."""
        input_ids, assistant_masks, has_explicit_loss_mask = (
            self._tokenize_with_generation_indices(
                tokenizer=tokenizer,
                messages=messages,
                tools=tools,
            )
        )
        ori_total_len = len(input_ids)
        if has_explicit_loss_mask and train_on_prompt:
            raise ValueError(
                "message-level loss_mask conflicts with train_on_prompt=True"
            )
        if has_explicit_loss_mask and history_mask_loss:
            raise ValueError(
                "message-level loss_mask conflicts with history_mask_loss=True"
            )

        input_ids, assistant_masks = self._truncate_to_assistant_boundary(
            input_ids=input_ids,
            assistant_masks=assistant_masks,
            max_length=max_length,
        )

        if train_on_prompt:
            labels = list(input_ids)
            return input_ids, labels, [1] * len(input_ids), ori_total_len

        labels, loss_mask = self._build_labels_from_assistant_mask(
            input_ids=input_ids,
            assistant_masks=assistant_masks,
            ignore_index=ignore_index,
            history_mask_loss=history_mask_loss,
        )
        return input_ids, labels, loss_mask, ori_total_len


@dataclass
class Ernie55HFTemplate(HFChatTemplate):
    def _tokenize_with_generation_indices(
        self,
        tokenizer: "AutoTokenizerFromHF",
        messages: Sequence[Dict[str, Any]],
        tools: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Tuple[List[int], List[int]]:
        """Parse JSON function arguments before ERNIE template rendering."""
        normalized = deepcopy(list(messages))
        for message in normalized:
            for tool_call in message.get("tool_calls") or []:
                function = tool_call["function"]
                if isinstance(function.get("arguments"), str):
                    function["arguments"] = json.loads(function["arguments"])
        return super()._tokenize_with_generation_indices(tokenizer, normalized, tools)


@dataclass
class Llama2Template(ChatTemplate):
    """LLaMA-2 Template"""

    def _encode(
        self,
        tokenizer: "AutoTokenizerFromHF",
        messages: Sequence[Dict[str, str]],
        system: str,
    ) -> List[List[int]]:
        """
        Encodes formatted inputs to pairs of token ids.
        Turn 0: prefix + system + query    resp
        Turn t: sep + query                resp
        """
        system = system or self.default_system
        encoded_messages = []
        for i, message in enumerate(messages):
            elements = []

            system_text = ""

            if i == 0:
                elements += self.format_prefix.apply()
                if system:
                    system_text = self.format_system.apply(content=system)[0]

            if i > 0 and i % 2 == 0:
                elements += self.format_separator.apply()

            if message["role"] == DataRoles.USER:
                elements += self.format_user.apply(
                    content=system_text + message["content"]
                )
            elif message["role"] == DataRoles.ASSISTANT:
                elements += self.format_assistant.apply(content=message["content"])
            else:
                raise NotImplementedError("Unexpected role: {}".format(message["role"]))

            encoded_messages.append(self._convert_elements_to_ids(tokenizer, elements))

        return encoded_messages


MAPPING_NAME_TO_TEMPLATE: Dict[str, ChatTemplate] = {}


def _register_chat_template(
    name: str,
    cls: Type[ChatTemplate] = ChatTemplate,
    format_user: Optional[Formatter] = None,
    format_assistant: Optional[Formatter] = None,
    format_system: Optional[Formatter] = None,
    format_separator: Optional[Formatter] = None,
    format_prefix: Optional[Formatter] = None,
    default_system: str = "",
    stop_words: Sequence[str] = [],
    efficient_eos: bool = False,
    replace_eos: bool = False,
    mm_plugin: Optional[MMPlugin] = None,
    chat_template: Optional[str] = None,
    chat_template_kwargs: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Registers a chat template.

    To add the following chat template:
    ```
    [HUMAN]:
    user prompt here
    [AI]:
    model response here

    [HUMAN]:
    user prompt here
    [AI]:
    model response here
    ```

    The corresponding code should be:
    ```
    _register_chat_template(
        name="custom",
        format_user=StringFormatter(slots=["[HUMAN]:\n{{content}}\n[AI]:\n"]),
        format_separator=EmptyFormatter(slots=["\n\n"]),
        efficient_eos=True,
    )
    ```
    """
    if name in MAPPING_NAME_TO_TEMPLATE:
        raise ValueError(f"Cannot register duplicate template with name {name}.")

    template = cls(
        format_user=format_user,
        format_assistant=format_assistant,
        format_system=format_system,
        format_separator=format_separator,
        format_prefix=format_prefix,
        default_system=default_system,
        stop_words=stop_words,
        efficient_eos=efficient_eos,
        replace_eos=replace_eos,
        mm_plugin=mm_plugin,
    )
    if chat_template is not None:
        if not isinstance(template, HFChatTemplate):
            raise ValueError("chat_template can only be set for HFChatTemplate.")
        template.chat_template = chat_template
    if chat_template_kwargs is not None:
        if not isinstance(template, HFChatTemplate):
            raise ValueError("chat_template_kwargs can only be set for HFChatTemplate.")
        template.chat_template_kwargs = dict(chat_template_kwargs)

    MAPPING_NAME_TO_TEMPLATE[name] = template


def get_support_templates() -> List[str]:
    """
    Returns a list of supported chat templates.
    """
    return list(MAPPING_NAME_TO_TEMPLATE.keys())


def _read_builtin_chat_template(filename: str) -> str:
    """Read a packaged Jinja chat template."""
    return (
        resources.files("loongforge.data.chat_templates")
        .joinpath(filename)
        .read_text(encoding="utf-8")
    )


_register_chat_template(
    name="kimi-k2.5-hf",
    cls=HFChatTemplate,
    chat_template=_read_builtin_chat_template("kimi_k2_5_training.jinja"),
    mm_plugin=KimiPlugin(
        image_token="<|media_content|>",
        video_token="<|media_content|>",
        merge_kernel_size=(2, 2),
        temporal_merge_kernel_size=4,
    ),
)


_register_chat_template(
    name="kimi-k2.6-hf",
    cls=HFChatTemplate,
    chat_template=_read_builtin_chat_template("kimi_k2_5_training.jinja"),
    mm_plugin=KimiPlugin(
        image_token="<|media_content|>",
        video_token="<|media_content|>",
        merge_kernel_size=(2, 2),
        temporal_merge_kernel_size=4,
    ),
)


_register_chat_template(
    name="kimi-k2.7-code-hf",
    cls=HFChatTemplate,
    chat_template=_read_builtin_chat_template("kimi_k2_7_code_training.jinja"),
    mm_plugin=KimiPlugin(
        image_token="<|media_content|>",
        video_token="<|media_content|>",
        merge_kernel_size=(2, 2),
        temporal_merge_kernel_size=4,
    ),
)

# XTML generation blocks define the assistant loss mask.
_register_chat_template(
    name="kimi-k3-hf",
    cls=HFChatTemplate,
    chat_template=_read_builtin_chat_template("kimi_k3_hf_training.jinja"),
    stop_words=["<|end_of_msg|>"],
    mm_plugin=KimiPlugin(
        image_token="<|media_content|>",
        video_token="<|media_content|>",
        merge_kernel_size=(2, 2),
        temporal_merge_kernel_size=4,
        include_image_size=True,
    ),
)


_register_chat_template(
    name="qwen1.5-hf",
    cls=HFChatTemplate,
    chat_template=_read_builtin_chat_template("qwen_chat_hf_training.jinja"),
)

_register_chat_template(
    name="qwen2-hf",
    cls=HFChatTemplate,
    chat_template=_read_builtin_chat_template("qwen_chat_hf_training.jinja"),
)

_register_chat_template(
    name="qwen2.5-hf",
    cls=HFChatTemplate,
    chat_template=_read_builtin_chat_template("qwen2_5_hf_training.jinja"),
)

_register_chat_template(
    name="qwen3-hf",
    cls=HFChatTemplate,
    chat_template=_read_builtin_chat_template("qwen3_hf_training.jinja"),
)

_register_chat_template(
    name="qwen3-coder-hf",
    cls=HFChatTemplate,
    chat_template=_read_builtin_chat_template("qwen3_coder_hf_training.jinja"),
)

_register_chat_template(
    name="qwen3-next-hf",
    cls=HFChatTemplate,
    chat_template=_read_builtin_chat_template("qwen3_next_hf_training.jinja"),
)

_register_chat_template(
    name="qwen3.5-hf",
    cls=HFChatTemplate,
    chat_template=_read_builtin_chat_template("qwen3_5_think_hf_training.jinja"),
    mm_plugin=Qwen3VLPlugin(image_token="<|image_pad|>", video_token="<|video_pad|>"),
)

_register_chat_template(
    name="qwen3.5-think-hf",
    cls=HFChatTemplate,
    chat_template=_read_builtin_chat_template("qwen3_5_think_hf_training.jinja"),
    mm_plugin=Qwen3VLPlugin(image_token="<|image_pad|>", video_token="<|video_pad|>"),
)

_register_chat_template(
    name="qwen3.5-nothink-hf",
    cls=HFChatTemplate,
    chat_template=_read_builtin_chat_template("qwen3_5_nothink_hf_training.jinja"),
    mm_plugin=Qwen3VLPlugin(image_token="<|image_pad|>", video_token="<|video_pad|>"),
)

_register_chat_template(
    name="qwen3.8-hf",
    cls=HFChatTemplate,
    chat_template=_read_builtin_chat_template("qwen3_8_hf_training.jinja"),
    chat_template_kwargs={
        "enable_thinking": False,
        "reasoning_effort": "low",
        "preserve_thinking": True,
    },
    mm_plugin=Qwen3VLPlugin(image_token="<|image_pad|>", video_token="<|video_pad|>"),
)

_register_chat_template(
    name="qwen3.6-hf",
    cls=HFChatTemplate,
    chat_template=_read_builtin_chat_template("qwen3_6_hf_training.jinja"),
    mm_plugin=Qwen3VLPlugin(image_token="<|image_pad|>", video_token="<|video_pad|>"),
)

_register_chat_template(
    name="qwen2.5-vl-hf",
    cls=HFChatTemplate,
    chat_template=_read_builtin_chat_template("qwen2_5_vl_hf_training.jinja"),
    mm_plugin=Qwen2VLPlugin(image_token="<|image_pad|>", video_token="<|video_pad|>"),
)

_register_chat_template(
    name="qwen3-vl-hf",
    cls=HFChatTemplate,
    chat_template=_read_builtin_chat_template("qwen3_vl_hf_training.jinja"),
    mm_plugin=Qwen3VLPlugin(image_token="<|image_pad|>", video_token="<|video_pad|>"),
)

_register_chat_template(
    name="llava-onevision-hf",
    cls=HFChatTemplate,
    chat_template=_read_builtin_chat_template("qwen_chat_hf_training.jinja"),
)

_register_chat_template(
    name="minicpm-v-4.6-hf",
    cls=HFChatTemplate,
    chat_template=_read_builtin_chat_template("minicpm_v_4_6_hf_training.jinja"),
    mm_plugin=MiniCPMV46Plugin(image_token="<|image_pad|>"),
)

_register_chat_template(
    name="deepseek-v2-hf",
    cls=HFChatTemplate,
    chat_template=_read_builtin_chat_template("deepseek_v2_hf_training.jinja"),
)

_register_chat_template(
    name="deepseek-v3-hf",
    cls=HFChatTemplate,
    chat_template=_read_builtin_chat_template("deepseek_v3_hf_training.jinja"),
)

_register_chat_template(
    name="internlm2.5-hf",
    cls=HFChatTemplate,
    chat_template=_read_builtin_chat_template("internlm2_5_hf_training.jinja"),
)

_register_chat_template(
    name="mimo-v2-hf",
    cls=HFChatTemplate,
    chat_template=_read_builtin_chat_template("mimo_v2_hf_training.jinja"),
)


_register_chat_template(
    name="empty",
    efficient_eos=True,
)


_register_chat_template(
    name="default",
    format_user=StringFormatter(slots=["Human: {{content}}\nAssistant:"]),
    format_system=StringFormatter(slots=["{{content}}\n"]),
    format_separator=EmptyFormatter(slots=["\n"]),
)


_register_chat_template(
    name="alpaca",
    format_user=StringFormatter(
        slots=["### Instruction:\n{{content}}\n\n### Response:\n"]
    ),
    format_separator=EmptyFormatter(slots=["\n\n"]),
    default_system=(
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
    ),
)


_register_chat_template(
    name="baichuan",
    format_user=StringFormatter(
        slots=[{"token": "<reserved_102>"}, "{{content}}", {"token": "<reserved_103>"}]
    ),
    efficient_eos=True,
)


_register_chat_template(
    name="baichuan2",
    format_user=StringFormatter(slots=["<reserved_106>{{content}}<reserved_107>"]),
    efficient_eos=True,
)


_register_chat_template(
    name="llama2",
    cls=Llama2Template,
    format_user=StringFormatter(slots=[{"bos_token"}, "[INST] {{content}} [/INST]"]),
    format_system=StringFormatter(slots=["<<SYS>>\n{{content}}\n<</SYS>>\n\n"]),
)


_register_chat_template(
    name="llama2_zh",
    cls=Llama2Template,
    format_user=StringFormatter(slots=[{"bos_token"}, "[INST] {{content}} [/INST]"]),
    format_system=StringFormatter(slots=["<<SYS>>\n{{content}}\n<</SYS>>\n\n"]),
    default_system="You are a helpful assistant. 你是一个乐于助人的助手。",
)


_register_chat_template(
    name="llama3",
    format_user=StringFormatter(
        slots=[
            (
                "<|start_header_id|>user<|end_header_id|>\n\n{{content}}<|eot_id|>"
                "<|start_header_id|>assistant<|end_header_id|>\n\n"
            )
        ]
    ),
    format_system=StringFormatter(
        slots=["<|start_header_id|>system<|end_header_id|>\n\n{{content}}<|eot_id|>"]
    ),
    format_prefix=EmptyFormatter(slots=[{"bos_token"}]),
    stop_words=["<|eot_id|>"],
    replace_eos=True,
)

_register_chat_template(
    name="llama3.1",
    format_user=StringFormatter(
        slots=[
            (
                "<|start_header_id|>user<|end_header_id|>\n\n{{content}}<|eot_id|>"
                "<|start_header_id|>assistant<|end_header_id|>\n\n"
            )
        ]
    ),
    format_system=StringFormatter(
        slots=["<|start_header_id|>system<|end_header_id|>\n\n{{content}}<|eot_id|>"]
    ),
    format_prefix=EmptyFormatter(slots=[{"bos_token"}]),
    stop_words=["<|eot_id|>"],
    replace_eos=True,
)


_register_chat_template(
    name="mistral",
    format_user=StringFormatter(slots=["[INST] {{content}} [/INST]"]),
    format_prefix=EmptyFormatter(slots=[{"bos_token"}]),
)


_register_chat_template(
    name="qwen",
    format_user=StringFormatter(
        slots=["<|im_start|>user\n{{content}}<|im_end|>\n<|im_start|>assistant\n"]
    ),
    format_system=StringFormatter(
        slots=["<|im_start|>system\n{{content}}<|im_end|>\n"]
    ),
    format_separator=EmptyFormatter(slots=["\n"]),
    default_system="You are a helpful assistant.",
    stop_words=["<|im_end|>"],
    replace_eos=True,
)

_register_chat_template(
    name="qwen2-vl",
    format_user=StringFormatter(
        slots=["<|im_start|>user\n{{content}}<|im_end|>\n<|im_start|>assistant\n"]
    ),
    format_system=StringFormatter(
        slots=["<|im_start|>system\n{{content}}<|im_end|>\n"]
    ),
    format_separator=EmptyFormatter(slots=["\n"]),
    default_system="You are a helpful assistant.",
    stop_words=["<|im_end|>"],
    replace_eos=True,
    mm_plugin=Qwen2VLPlugin(image_token="<|image_pad|>", video_token="<|video_pad|>"),
)

_register_chat_template(
    name="qwen3-vl",
    format_user=StringFormatter(slots=["<|im_start|>user\n{{content}}<|im_end|>\n<|im_start|>assistant\n"]),
    format_system=StringFormatter(slots=["<|im_start|>system\n{{content}}<|im_end|>\n"]),
    format_separator=EmptyFormatter(slots=["\n"]),
    default_system="You are a helpful assistant.",
    stop_words=["<|im_end|>"],
    replace_eos=True,
    mm_plugin=Qwen3VLPlugin(image_token="<|image_pad|>", video_token="<|video_pad|>"),
)

_register_chat_template(
    name="deepseek",
    format_user=StringFormatter(slots=["User: {{content}}\n\nAssistant:"]),
    format_system=StringFormatter(slots=["{{content}}\n\n"]),
    format_prefix=EmptyFormatter(slots=[{"bos_token"}]),
)

_register_chat_template(
    name="deepseek3",
    format_user=StringFormatter(slots=["<｜User｜>{{content}}<｜Assistant｜>"]),
    format_prefix=EmptyFormatter(slots=[{"bos_token"}]),
)

_register_chat_template(
    name="deepseek4",
    format_user=StringFormatter(slots=["<｜User｜>{{content}}<｜Assistant｜><think>"]),
    format_system=StringFormatter(slots=["{{content}}"]),
    format_prefix=EmptyFormatter(slots=[{"bos_token"}]),
)

_register_chat_template(
    name="deepseek4.1",
    format_user=StringFormatter(slots=["<｜User｜>{{content}}<｜Assistant｜></think>"]),
    format_system=StringFormatter(slots=["{{content}}"]),
    format_prefix=EmptyFormatter(slots=[{"bos_token"}]),
)

_register_chat_template(
    name="deepseek3.1-nothink",
    format_user=StringFormatter(slots=["<｜User｜>{{content}}<｜Assistant｜></think>"]),
    format_prefix=EmptyFormatter(slots=[{"bos_token"}]),
)

_register_chat_template(
    name="minimax-m2",
    format_user=StringFormatter(slots=["]~b]user\n{{content}}[e~[\n]~b]ai\n"]),
    format_assistant=StringFormatter(slots=["{{content}}[e~[\n"]),
    format_system=StringFormatter(slots=["]~!b[]~b]system\n{{content}}[e~[\n"]),
    stop_words=["[e~["],
)

_register_chat_template(
    name="no-template",
    format_user=StringFormatter(slots=["{{content}}"]),
    format_prefix=EmptyFormatter(slots=[{"bos_token"}]),
)

_register_chat_template(
    name="mimo",
    format_user=StringFormatter(slots=["<|im_start|>user\n{{content}}<|im_end|>\n<|im_start|>assistant\n"]),
    format_system=StringFormatter(slots=["<|im_start|>system\n{{content}}<|im_end|>\n"]),
    format_separator=EmptyFormatter(slots=["\n"]),
    default_system="You are a helpful assistant.",
    stop_words=["<|im_end|>"],
    replace_eos=True,
)

# Kimi K2.5 chat template
# Format: <|im_user|>user<|im_middle|>{content}<|im_end|><|im_assistant|>assistant\
#   <|im_middle|><think></think>{response}<|im_end|>
_register_chat_template(
    name="kimi-k2.5",
    format_user=StringFormatter(
        slots=["<|im_user|>user<|im_middle|>{{content}}<|im_end|><|im_assistant|>assistant<|im_middle|><think></think>"]
    ),
    format_system=StringFormatter(
        slots=["<|im_system|>system<|im_middle|>{{content}}<|im_end|>"]
    ),
    format_assistant=StringFormatter(
        slots=["{{content}}<|im_end|>"]
    ),
    format_separator=EmptyFormatter(slots=[""]),
    stop_words=["<|im_end|>"],
    replace_eos=True,
    mm_plugin=KimiPlugin(
        image_token="<|media_content|>",
        video_token="<|media_content|>",
        merge_kernel_size=(2, 2),
        temporal_merge_kernel_size=4,
    ),
)

# Kimi K2.5 with thinking (reasoning) enabled
_register_chat_template(
    name="kimi-k2.5-think",
    format_user=StringFormatter(
        slots=["<|im_user|>user<|im_middle|>{{content}}<|im_end|><|im_assistant|>assistant<|im_middle|><think>"]
    ),
    format_system=StringFormatter(
        slots=["<|im_system|>system<|im_middle|>{{content}}<|im_end|>"]
    ),
    format_assistant=StringFormatter(
        slots=["{{content}}<|im_end|>"]
    ),
    format_separator=EmptyFormatter(slots=[""]),
    stop_words=["<|im_end|>"],
    replace_eos=True,
    mm_plugin=KimiPlugin(
        image_token="<|media_content|>",
        video_token="<|media_content|>",
        merge_kernel_size=(2, 2),
        temporal_merge_kernel_size=4,
    ),
)

# Kimi K2.6 uses the same chat format and shared Kimi multimodal plugin as K2.5.
_register_chat_template(
    name="kimi-k2.6",
    format_user=StringFormatter(
        slots=["<|im_user|>user<|im_middle|>{{content}}<|im_end|><|im_assistant|>assistant<|im_middle|><think></think>"]
    ),
    format_system=StringFormatter(
        slots=["<|im_system|>system<|im_middle|>{{content}}<|im_end|>"]
    ),
    format_assistant=StringFormatter(
        slots=["{{content}}<|im_end|>"]
    ),
    format_separator=EmptyFormatter(slots=[""]),
    stop_words=["<|im_end|>"],
    replace_eos=True,
    mm_plugin=KimiPlugin(
        image_token="<|media_content|>",
        video_token="<|media_content|>",
        merge_kernel_size=(2, 2),
        temporal_merge_kernel_size=4,
    ),
)

_register_chat_template(
    name="kimi-k2.6-think",
    format_user=StringFormatter(
        slots=["<|im_user|>user<|im_middle|>{{content}}<|im_end|><|im_assistant|>assistant<|im_middle|><think>"]
    ),
    format_system=StringFormatter(
        slots=["<|im_system|>system<|im_middle|>{{content}}<|im_end|>"]
    ),
    format_assistant=StringFormatter(
        slots=["{{content}}<|im_end|>"]
    ),
    format_separator=EmptyFormatter(slots=[""]),
    stop_words=["<|im_end|>"],
    replace_eos=True,
    mm_plugin=KimiPlugin(
        image_token="<|media_content|>",
        video_token="<|media_content|>",
        merge_kernel_size=(2, 2),
        temporal_merge_kernel_size=4,
    ),
)

_register_chat_template(
    name="glm5",
    format_user=StringFormatter(slots=["<|user|>{{content}}<|assistant|>"]),
    format_assistant=StringFormatter(slots=["{{content}}"]),
    format_system=StringFormatter(slots=["<|system|>{{content}}"]),
    format_prefix=EmptyFormatter(slots=["[gMASK]<sop>"]),
    stop_words=["<|user|>", "<|observation|>"],
    efficient_eos=True,
)

# GLM-5.2 changes the prompt format relative to GLM-5: a `Reasoning Effort` system line
# (default Max, `high` selectable via --chat-template-kwargs), an empty `<think></think>`
# pair on non-thinking turns where 5.1 emitted a bare `</think>`, and a multi-modal
# refusal reminder. Registered as an HFChatTemplate so OpenAI-style SFT gets assistant-only
# loss masks from the template's generation blocks.
_register_chat_template(
    name="glm5.2-hf",
    cls=HFChatTemplate,
    chat_template=_read_builtin_chat_template("glm5_2_hf_training.jinja"),
    stop_words=["<|user|>", "<|observation|>"],
    mm_plugin=KimiPlugin(
        image_token="<|image|>",
        video_token=None,
        merge_kernel_size=(2, 2),
        image_prefix="<|begin_of_image|>",
        image_suffix="<|end_of_image|>",
    ),
)

# GLM-5.3-Flash prompt format: Reasoning Effort system line (max/high/low, default max,
# selectable via --chat-template-kwargs), a `clear_thinking` switch, tool_reference
# responses, and real image/video/audio token emission inside the template.
# Registered as an HFChatTemplate so OpenAI-style SFT gets assistant-only loss masks
# from the template's generation blocks. Video SFT additionally needs plugin support
# for the <|begin_of_video|>/<|end_of_video|> wrapper.
_register_chat_template(
    name="glm5.3-hf",
    cls=HFChatTemplate,
    chat_template=_read_builtin_chat_template("glm5_3_hf_training.jinja"),
    stop_words=["<|user|>", "<|assistant|>"],
    mm_plugin=KimiPlugin(
        image_token="<|image|>",
        video_token=None,
        merge_kernel_size=(2, 2),
        image_prefix="<|begin_of_image|>",
        image_suffix="<|end_of_image|>",
    ),
)

_register_chat_template(
    name="ernie5.5-hf",
    cls=Ernie55HFTemplate,
    chat_template=_read_builtin_chat_template("ernie55_hf_training.jinja"),
    stop_words=["<|ernie:im_end|>"],
)
