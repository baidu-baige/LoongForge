# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Parse Megatron ``pipeline-model-parallel-layout`` strings into virtual stages.

The layout string describes every virtual pipeline stage (there are
``pipeline_parallel * virtual_pipeline_parallel`` of them) as a ``|`` separated
list of segments. Each segment lists the modules living on that stage using
single-character items:

- ``E`` embedding
- ``t`` transformer / decoder layer
- ``m`` MTP (multi-token prediction) layer
- ``L`` loss / output-logits projection

``(group)*N`` repeats ``group`` ``N`` times, so
``"Etttt|ttt|(tttt|)*5tttt|(tttt|)*7ttmL"`` expands to 16 stages.

Stages are enumerated in Megatron schedule order (vpp-rank major, pp-rank
minor): flat index ``i`` maps to ``pp_rank = i % pipeline_parallel`` and
``vpp_rank = i // pipeline_parallel``. Decoder layers are assigned to stages in
that same order, so the first stage owns the lowest-numbered decoder layers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .errors import ConfigError

# Item characters recognised inside a layout stage segment.
_DECODER = "t"
_EMBEDDING = "E"
_LOSS = "L"
_MTP = "m"
_KNOWN_ITEMS = {_DECODER, _EMBEDDING, _LOSS, _MTP}

_GROUP_RE = re.compile(r"\(([^()]*)\)\s*\*\s*(\d+)")


@dataclass(frozen=True)
class VirtualStage:
    """One virtual pipeline stage and the modules it owns."""

    index: int          # flat virtual-stage index in schedule order
    pp_rank: int        # physical pipeline rank that runs this stage
    vpp_rank: int       # virtual pipeline (model chunk) rank
    decoder_start: int  # first decoder layer owned by the stage
    decoder_end: int    # one past the last decoder layer owned by the stage
    embedding: bool = False
    loss: bool = False
    mtp_layers: int = 0
    tokens: str = ""    # raw item string, kept for auditing

    @property
    def num_decoder_layers(self) -> int:
        return self.decoder_end - self.decoder_start

    def module_labels(self) -> list[str]:
        labels: list[str] = []
        if self.embedding:
            labels.append("embedding")
        if self.mtp_layers:
            labels.append(f"mtp x{self.mtp_layers}")
        if self.loss:
            labels.append("output_logits")
        return labels


def expand_layout(spec: str) -> str:
    """Expand every ``(group)*N`` repetition in a layout string."""
    if not isinstance(spec, str) or not spec.strip():
        raise ConfigError("pipeline-model-parallel-layout must be a non-empty string")
    text = "".join(spec.split())  # tolerate incidental whitespace
    previous = None
    while previous != text:
        previous = text
        text = _GROUP_RE.sub(lambda match: match.group(1) * int(match.group(2)), text)
    if "(" in text or ")" in text or "*" in text:
        raise ConfigError(f"malformed repetition in pipeline layout: {spec!r}")
    return text


def parse_layout_segments(spec: str) -> list[str]:
    """Return the ``|`` separated stage segments of a layout string."""
    text = expand_layout(spec)
    if text.endswith("|"):
        text = text[:-1]  # a single trailing pipe is idiomatic
    segments = text.split("|")
    for segment in segments:
        if segment == "":
            raise ConfigError(f"pipeline layout has an empty stage segment: {spec!r}")
        for char in segment:
            if char not in _KNOWN_ITEMS:
                raise ConfigError(
                    f"unsupported layout item {char!r} in {spec!r}; "
                    f"expected one of {sorted(_KNOWN_ITEMS)}"
                )
    return segments


def build_virtual_stages_from_layout(
    spec: str, pipeline_parallel: int, virtual_pipeline_parallel: int,
) -> list[VirtualStage]:
    """Turn a layout string into ordered :class:`VirtualStage` descriptors."""
    if pipeline_parallel <= 0 or virtual_pipeline_parallel <= 0:
        raise ConfigError("pipeline_parallel and virtual_pipeline_parallel must be positive")
    segments = parse_layout_segments(spec)
    expected = pipeline_parallel * virtual_pipeline_parallel
    if len(segments) != expected:
        raise ConfigError(
            f"pipeline layout defines {len(segments)} stages, but "
            f"pipeline_parallel * virtual_pipeline_parallel = {expected}"
        )
    stages: list[VirtualStage] = []
    cursor = 0
    for index, segment in enumerate(segments):
        decoders = segment.count(_DECODER)
        start, end = cursor, cursor + decoders
        cursor = end
        stages.append(VirtualStage(
            index=index,
            pp_rank=index % pipeline_parallel,
            vpp_rank=index // pipeline_parallel,
            decoder_start=start,
            decoder_end=end,
            embedding=_EMBEDDING in segment,
            loss=_LOSS in segment,
            mtp_layers=segment.count(_MTP),
            tokens=segment,
        ))
    return stages
