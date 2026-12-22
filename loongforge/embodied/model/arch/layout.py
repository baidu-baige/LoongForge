# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""L1 layout: label table and segment table of the concatenated sequence (Lane A).

Signatures follow ``docs/design/mot_layer_interfaces.zh-CN.md`` §3.2.
``labels_of`` is the entirety of interface I2: Lane C's per-frame timestep and
``BroadcastSpec.axes`` may only align through the labels defined here, never
by guessing an axis from a tensor shape.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, ClassVar, Literal

import torch
from torch import Tensor

from .pairs import check_pairs, keys_of, pairs, value_of

if TYPE_CHECKING:  # Annotation only: layout must not depend on L0/L2 at runtime
    from .geometry import GeometrySpec
    from .spec.world import WorldModelSpec
    from .streams.spec import StreamSpec
    from .visibility.combine import Visibility
    from .visibility.mask import AttentionPlan

__all__ = ["ChunkWindowLayout", "SegmentRange", "TokenLayout", "LabelView"]


@dataclass(frozen=True)
class SegmentRange:
    """The half-open interval [start, stop) a stream occupies after concat.

    The name was changed from the earlier ``Segment`` to keep it distinct from
    the rejected EasyWAM ``AttentionSegment`` interval-algebra design: this
    class **records positions only** and carries no visibility semantics.

    Attributes:
        stream: Name of the owning stream, same namespace as ``StreamSpec.name``.
        start: First index, inclusive.
        stop: End index, exclusive.
    """

    stream: str
    start: int
    stop: int

    def __post_init__(self) -> None:
        if not self.stream:
            raise ValueError("SegmentRange.stream must not be empty")
        if self.start < 0 or self.stop < self.start:
            raise ValueError(
                f"SegmentRange({self.stream!r}): invalid interval "
                f"[{self.start}, {self.stop})"
            )

    @property
    def length(self) -> int:
        """``stop - start``. Derived, because a stored field could disagree."""
        return self.stop - self.start


@dataclass(frozen=True)
class TokenLayout:
    """Label table plus segment table of the concatenated sequence; carries I2.

    Why an **open label dict** instead of a closed enum: when a new visibility
    rule arrives, the label it needs is usually not in the existing enum
    (``noise_level`` entered exactly that way). An open dict means "add a
    rule" does not mean "edit this class".

    Default semantics (important): a missing label means **the rules that
    depend on it are unavailable**, not an error. For a model that never
    attaches ``noise_level``, the ``noise_gate`` rule simply returns all True
    rather than raising, which lets one visibility expression be reused across
    models.

    Invariants:
      - every label tensor's first dimension equals total, and carries **no
        batch dimension**;
      - segments are pairwise disjoint and their union is exactly [0, total);
      - segment order equals the actual concat order (this is what Lane B's
        C8 check verifies).

    Attributes:
        segments: Segments in **actual concat order**, same order as
            ``AttentionGroup.streams`` (C8 checks this).
        labels: ``(label name, [total] tensor)`` pairs, **batch independent**;
            read through ``labels_of`` / ``has_label`` / ``label_names``.
            frame / row / col / is_padding come from L0's
            ``GeometrySpec.build_labels()``; stream_id is appended by each stream
            via ``with_labels``; chunk is attached by the action stream, and
            noise_level by L3 when it adds noise. Batch-dependent validity
            travels on the other channel (``AttentionPlan.key_valid``).
    """

    segments: tuple[SegmentRange, ...]
    labels: tuple[tuple[str, Tensor], ...]

    def __post_init__(self) -> None:
        if not self.segments:
            raise ValueError(
                "TokenLayout.segments must not be empty (a single-stream "
                "model still has one segment)"
            )
        cursor = 0
        seen: set[str] = set()
        for seg in self.segments:
            if seg.stream in seen:
                raise ValueError(
                    f"TokenLayout: duplicate segment name {seg.stream!r}"
                )
            seen.add(seg.stream)
            if seg.start != cursor:
                raise ValueError(
                    f"TokenLayout: segment {seg.stream!r} has "
                    f"start={seg.start}, which does not join the previous "
                    f"stop={cursor} (segments must cover [0, total) without "
                    f"overlap)"
                )
            cursor = seg.stop
        check_pairs("TokenLayout.labels", self.labels, Tensor)
        for key, tensor in self.labels:
            if tensor.ndim != 1:
                raise ValueError(
                    f"TokenLayout.labels[{key!r}]: ndim must be 1 (labels "
                    f"carry no batch dimension; per-sample information "
                    f"travels on AttentionPlan.key_valid), got "
                    f"{tuple(tensor.shape)}"
                )
            if tensor.shape[0] != cursor:
                raise ValueError(
                    f"TokenLayout.labels[{key!r}]: length {tensor.shape[0]} "
                    f"!= total {cursor}"
                )

    # ---- Queries ----

    @property
    def total(self) -> int:
        """Total token count after concatenation."""
        return self.segments[-1].stop

    @property
    def stream_names(self) -> tuple[str, ...]:
        """Stream names as a tuple, in concat order."""
        return tuple(seg.stream for seg in self.segments)

    def has_label(self, key: str) -> bool:
        """Whether the label exists; rules use it to degrade when it is absent."""
        return key in self.label_names

    @property
    def label_names(self) -> tuple[str, ...]:
        """Label names, in the order they were attached."""
        return keys_of(self.labels)

    def labels_of(self, key: str) -> Tensor:
        """Return the [total] tensor of one label (interface I2).

        Raises ``KeyError`` listing the labels that do exist, so callers are
        expected to check ``has_label`` first. Lane C **must** fail when a
        label is missing instead of guessing the axis from a shape.
        """
        if not self.has_label(key):
            raise KeyError(
                f"TokenLayout has no label {key!r}; existing labels: "
                f"{sorted(self.label_names)}"
            )
        return value_of(self.labels, key)

    def range_of(self, stream: str) -> SegmentRange:
        """Return one stream's interval; the only basis for Lane B's split_by_layout."""
        for seg in self.segments:
            if seg.stream == stream:
                return seg
        raise KeyError(
            f"TokenLayout has no stream {stream!r}; existing streams: "
            f"{list(self.stream_names)}"
        )

    def phase_range(self, stream: str, phase: int) -> tuple[int, int] | None:
        """Return the stream-local ``(start, stop)`` of the tokens labelled ``phase``.

        None when the layout has no ``phase`` label or the stream has no such
        token. Raises ``ValueError`` when those tokens are not contiguous.
        """
        if not self.has_label("phase"):
            return None
        segment = self.range_of(stream)
        hits = torch.nonzero(self.labels_of("phase")[segment.start:segment.stop] == phase).flatten()
        if hits.numel() == 0:
            return None
        start, stop = int(hits[0]), int(hits[-1]) + 1
        if hits.numel() != stop - start:
            raise ValueError(f"stream {stream!r} phase {phase!r} tokens are not contiguous")
        return start, stop

    # ---- Transforms ----

    def merge_segments(self, names: Sequence[str], *, into: str) -> TokenLayout:
        """Join adjacent segments into one segment; labels are unchanged.

        Args:
            names: Segments to join, adjacent and in segment order.
            into: Name of the joined segment.

        Returns:
            A layout over the same tokens with ``names`` replaced by ``into``.

        Raises:
            ValueError: If ``names`` are not adjacent segments in order.
        """
        order = self.stream_names
        if len(names) < 2 or tuple(names) not in {order[i:i + len(names)] for i in range(len(order))}:
            raise ValueError(f"TokenLayout.merge_segments: {list(names)} are not adjacent segments of {list(order)}")
        first, last = self.range_of(names[0]), self.range_of(names[-1])
        segments: list[SegmentRange] = []
        for seg in self.segments:
            if seg.stream == names[0]:
                segments.append(SegmentRange(stream=into, start=first.start, stop=last.stop))
            elif seg.stream not in names:
                segments.append(seg)
        return TokenLayout(segments=tuple(segments), labels=self.labels)

    def split(self, packed: Tensor, *, dim: int = 1,
              streams: Sequence[str] | None = None) -> dict[str, Tensor]:
        """Slice a concatenated tensor back into a per-stream dict.

        This replaces the hand-written start/end cursors each model used to
        carry. When ``streams`` is None every segment is sliced; when given,
        only those segments are (the engine needs this on layers where just a
        subset of streams participates).
        """
        if packed.shape[dim] != self.total:
            raise ValueError(
                f"TokenLayout.split: packed.shape[{dim}]={packed.shape[dim]} "
                f"!= total {self.total}"
            )
        wanted = self.stream_names if streams is None else tuple(streams)
        out: dict[str, Tensor] = {}
        for name in wanted:
            seg = self.range_of(name)
            out[name] = packed.narrow(dim, seg.start, seg.length)
        return out

    def with_labels(self, **extra: Tensor) -> TokenLayout:
        """Return a new object with extra labels appended (this class is frozen).

        Used when a stream attaches its stream label.

        A name collision **raises instead of overwriting**: labels come from
        different owners (geometry / stream / L3 noising), and once overwriting
        is allowed the same label has two sources, with the later write winning
        silently.
        """
        clash = sorted(set(extra) & set(self.label_names))
        if clash:
            raise ValueError(
                f"TokenLayout.with_labels: labels already exist {clash}; "
                f"one label may have only one source"
            )
        return TokenLayout(segments=self.segments,
                           labels=self.labels + pairs(extra))

    def append_stream_tokens(
        self,
        stream: str,
        count: int,
        *,
        label_overrides: Mapping[str, int | bool] | None = None,
    ) -> TokenLayout:
        """Append ``count`` static tokens to ``stream`` and shift later segments.

        Copy the first ``count`` labels of the target stream, then replace the
        explicitly overridden labels. This preserves spatial coordinates for
        learned queries even when the original stream ends with padding.
        """
        if type(count) is not int or count <= 0:
            raise ValueError(f"TokenLayout.append_stream_tokens: count must be a positive integer, got {count!r}")
        target = self.range_of(stream)
        overrides = dict(label_overrides or {})
        unknown = sorted(set(overrides) - set(self.label_names))
        if unknown:
            raise KeyError(
                f"TokenLayout.append_stream_tokens: unknown label_overrides {unknown}; "
                f"known labels are {sorted(self.label_names)}"
            )
        if target.length < count:
            raise ValueError(
                f"TokenLayout.append_stream_tokens: stream {stream!r} has length "
                f"{target.length} < count {count}"
            )
        new_segments: list[SegmentRange] = []
        shifted = False
        for seg in self.segments:
            if seg.stream == stream:
                new_segments.append(SegmentRange(stream=seg.stream, start=seg.start, stop=seg.stop + count))
                shifted = True
            elif shifted:
                new_segments.append(SegmentRange(stream=seg.stream, start=seg.start + count, stop=seg.stop + count))
            else:
                new_segments.append(seg)
        new_labels: dict[str, Tensor] = {}
        for name, values in self.labels:
            if name in overrides:
                extra = torch.full((count,), overrides[name], dtype=values.dtype, device=values.device)
            else:
                extra = values[target.start:target.start + count]
            new_labels[name] = torch.cat((values[:target.stop], extra, values[target.stop:]))
        return TokenLayout(segments=tuple(new_segments), labels=pairs(new_labels))

    def label_views(self) -> tuple[LabelView, LabelView]:
        """Return the (query side, key side) label views handed to ``Predicate``."""
        return LabelView(self, "query"), LabelView(self, "key")

    @classmethod
    def from_geometry(cls, geometry: GeometrySpec,
                      streams: Sequence[StreamSpec], *,
                      token_counts: Mapping[str, int] | None = None
                      ) -> TokenLayout:
        """Materialize the layout from L0 geometry and the stream list.

        This is step 2 of ``WorldModel.__init__``.

        Only ``.name`` is read from ``streams``, and their order *is* the
        concat order (same order as ``AttentionGroup.streams`` -- exactly what
        C8 checks).

        ``token_counts`` gives the per-stream token count. When omitted the
        default convention applies: stream 0 is the one the geometry describes
        (the video backbone) and gets ``padded_seq_len``; every other stream
        gets ``action_horizon``. It is deliberately not a ``StreamSpec`` field
        because "how many tokens does this stream have" is decided by the
        geometry, not declared by the stream; two declarations would inevitably
        diverge.

        Labels attached here:
          stream_id  [total] long  numeric segment index, the position in ``stream_names``
          frame   [total] long  video tokens take the geometric frame index;
                                action tokens take
                                ``step // action_video_freq_ratio``, i.e. the
                                latent frame they align to
          row/col [total] long  video tokens take the geometric patch row and
                                column; action tokens get -1
          is_padding [total] bool  video tokens take the geometric alignment padding
                                flag; action tokens get False
          chunk   [total] long  chunk index of action tokens; video tokens -1

        ``noise_level`` is **not** attached here: it is the noise-bucket label
        appended by L3 through ``with_labels`` when it adds noise
        (interfaces §3.2).
        """
        names = [stream.name for stream in streams]
        if not names:
            raise ValueError("TokenLayout.from_geometry: streams must not be empty")
        counts = _resolve_token_counts(geometry, names, token_counts)
        segments: list[SegmentRange] = []
        cursor = 0
        for name in names:
            segments.append(SegmentRange(stream=name, start=cursor,
                                         stop=cursor + counts[name]))
            cursor += counts[name]
        return cls(segments=tuple(segments),
                   labels=pairs(_build_joint_labels(geometry, tuple(segments))))


@dataclass(frozen=True)
class LabelView:
    """The **one-sided** label view a predicate sees (query side or key side).

    Why it exists: every rule is written as an elementwise expression such as
    ``q.get("frame") >= k.get("frame")``, which requires both sides to already
    be reshaped into broadcastable shapes. If each rule did its own unsqueeze,
    the one that gets it backwards would not fail -- it would silently reverse
    the causal direction.

    Attributes:
        layout: The layout whose labels are being viewed.
        side: Either ``"query"`` or ``"key"``.
    """

    layout: TokenLayout
    side: Literal["query", "key"]

    def __post_init__(self) -> None:
        if self.side not in ("query", "key"):
            raise ValueError(
                f"LabelView.side must be 'query' or 'key', got {self.side!r}"
            )

    def has(self, key: str) -> bool:
        """Whether the label exists; a rule degrades to all True when it does not."""
        return self.layout.has_label(key)

    def get(self, key: str) -> Tensor:
        """Return the label reshaped to broadcast: [L, 1] on query, [1, L] on key."""
        flat = self.layout.labels_of(key)
        return flat.unsqueeze(1) if self.side == "query" else flat.unsqueeze(0)

    def positions(self) -> Tensor:
        """Token indices on this side, shaped like ``get``.

        Rules such as ``prefix_only`` that read no label and only look at
        position use this instead of their own arange plus unsqueeze (getting
        that backwards does not fail, it just moves the prefix to the other
        side).
        """
        flat = torch.arange(self.layout.total, dtype=torch.long)
        return flat.unsqueeze(1) if self.side == "query" else flat.unsqueeze(0)


def _resolve_token_counts(geometry: GeometrySpec, names: Sequence[str],
                          given: Mapping[str, int] | None) -> dict[str, int]:
    """Per-stream token counts.

    An explicit table wins; otherwise the default convention documented on
    ``from_geometry`` applies.
    """
    if given is not None:
        missing = sorted(set(names) - set(given))
        stray = sorted(set(given) - set(names))
        if missing or stray:
            raise ValueError(
                f"TokenLayout.from_geometry: token_counts must cover the "
                f"stream list exactly {list(names)}; missing {missing}, "
                f"extra {stray}"
            )
        for name in names:
            if given[name] <= 0:
                raise ValueError(
                    f"TokenLayout.from_geometry: stream {name!r} token count "
                    f"must be positive, got {given[name]}"
                )
        if given[names[0]] != geometry.padded_seq_len:
            raise ValueError(
                f"TokenLayout.from_geometry: stream 0 {names[0]!r} has token "
                f"count {given[names[0]]} != geometry.padded_seq_len "
                f"{geometry.padded_seq_len}. The video backbone length has "
                "geometry as its only source (INV-2: the single source of "
                "static shape)"
            )
        return dict(given)
    counts = {names[0]: geometry.padded_seq_len}
    for name in names[1:]:
        if geometry.action_horizon <= 0:
            raise ValueError(
                f"TokenLayout.from_geometry: stream {name!r} would take "
                "action_horizon tokens by the default convention, but "
                "geometry.action_horizon=0 (this geometry declares it has no "
                "action stream). Pass token_counts explicitly"
            )
        counts[name] = geometry.action_horizon
    return counts


def _build_joint_labels(geometry: GeometrySpec,
                        segments: tuple[SegmentRange, ...]
                        ) -> dict[str, Tensor]:
    """Spread the geometric labels across the concatenated sequence.

    Also attaches the stream and chunk labels.

    The fill value is deliberately -1 rather than 0: if an action token's
    ``row`` were 0, a spatial-locality rule would treat it as "row 0" and take
    effect silently. -1 matches no real row index.
    """
    total = segments[-1].stop
    frame = torch.full((total,), -1, dtype=torch.long)
    row = torch.full((total,), -1, dtype=torch.long)
    col = torch.full((total,), -1, dtype=torch.long)
    chunk = torch.full((total,), -1, dtype=torch.long)
    pad = torch.zeros(total, dtype=torch.bool)
    stream = torch.empty(total, dtype=torch.long)
    for code, seg in enumerate(segments):
        stream[seg.start:seg.stop] = code

    video = segments[0]
    geo = geometry.build_labels()
    sl = slice(video.start, video.stop)
    frame[sl] = geo["frame"]
    row[sl] = geo["row"]
    col[sl] = geo["col"]
    pad[sl] = geo["is_padding"]

    ratio = geometry.action_video_freq_ratio
    for seg in segments[1:]:
        step = torch.arange(seg.length, dtype=torch.long)
        # An action token's frame and chunk are the same number: the chunk
        # index is the latent frame it aligns to. Two labels rather than one,
        # because frame_causal and chunk_causal are two separate rules, and in
        # a three-stream model (motus) action chunks and latent frames are no
        # longer one-to-one.
        aligned = step // ratio
        chunk[seg.start:seg.stop] = aligned
        frame[seg.start:seg.stop] = aligned
    return {"stream_id": stream, "frame": frame, "row": row, "col": col,
            "is_padding": pad, "chunk": chunk}


@dataclass(frozen=True)
class ChunkWindowLayout:
    """A ``WorldModelSpec.step_layout`` that packs a video and an action stream with their condition copies.

    One step packs every sample into one sequence, in four blocks plus padding:
    ``[video noisy | video condition | action noisy | action condition | pad]``.
    The first two form the ``video`` segment, the rest the ``action``
    segment, so the trunk padding stays with the last trunk member. A chunk
    size and an attention window are drawn on the host generator every step,
    in that order (LingBot-VA's draw order).

    Attributes:
        visibility: Visibility of a step for a drawn window, over the
            ``sample_id``, ``frame`` and ``noise`` labels.
        chunk_size: Largest chunk drawn; the draw is ``randint(1, chunk_size + 1)``.
        window_size: Largest window drawn; the draw is ``randint(min_window, window_size + 1)``.
        min_window: Smallest window drawn.
        pad_multiple: The packed sequence is padded to a multiple of this.
        patch: Video patch size ``(t, h, w)``.
    """

    NOISY: ClassVar[int] = 0
    """``noise`` label of the noised copies."""
    CLEAN: ClassVar[int] = 1
    """``noise`` label of the condition copies."""

    visibility: Callable[[int], Visibility]
    chunk_size: int = 4
    window_size: int = 64
    min_window: int = 4
    pad_multiple: int = 128
    patch: tuple[int, int, int] = (1, 2, 2)

    def __post_init__(self) -> None:
        if self.chunk_size < 1 or not 1 <= self.min_window <= self.window_size or self.pad_multiple < 1:
            raise ValueError(f"ChunkWindowLayout needs chunk_size >= 1 and 1 <= min_window <= window_size, got {self}")

    def __call__(self, spec: WorldModelSpec, raw: Mapping[str, Tensor]
                 ) -> tuple[TokenLayout, tuple[AttentionPlan, ...]]:
        # The visibility package imports this module.
        from .visibility.mask import AttentionPlan

        chunk = int(torch.randint(1, self.chunk_size + 1, (1,)).item())
        window = int(torch.randint(self.min_window, self.window_size + 1, (1,)).item())
        video, action = raw["video"], raw["action"]
        layout, structural = _step_plan(self, tuple(video.shape), tuple(action.shape), chunk, window, video.device)
        return layout, (AttentionPlan(structural=structural, layout=layout),)

    def build(self, video_shape: tuple[int, ...], action_shape: tuple[int, ...], *, chunk: int) -> TokenLayout:
        """The layout of raw video ``[B, C, F, H, W]`` and action ``[B, C, F, T, 1]`` tensors.

        Labels: ``sample_id``, ``frame`` (``2 * (frame // chunk)``, plus one
        for action), ``noise`` (0 noisy, 1 condition) and ``phase``; padding
        carries -1 on every label.
        """
        # The visibility package imports this module.
        from .visibility.phases import Phase

        batch, _, frames, height, width = video_shape
        p_t, p_h, p_w = self.patch
        video_frames = torch.arange(frames // p_t).repeat_interleave((height // p_h) * (width // p_w))
        action_frames = torch.arange(action_shape[2]).repeat_interleave(action_shape[3] * action_shape[4])
        video_frame = (video_frames // chunk * 2).repeat(batch)
        action_frame = (action_frames // chunk * 2 + 1).repeat(batch)
        video_sample = torch.arange(batch).repeat_interleave(video_frames.numel())
        action_sample = torch.arange(batch).repeat_interleave(action_frames.numel())
        blocks = (
            (video_sample, video_frame, self.NOISY, Phase.FUTURE),
            (video_sample, video_frame, self.CLEAN, Phase.CURRENT),
            (action_sample, action_frame, self.NOISY, Phase.ACTION),
            (action_sample, action_frame, self.CLEAN, Phase.ACTION_CONDITION),
        )
        total = sum(block[0].numel() for block in blocks)
        pad = (-total) % self.pad_multiple
        filler = torch.full((pad,), -1, dtype=torch.long)

        def label(parts: list[Tensor]) -> Tensor:
            return torch.cat([*parts, filler])

        labels = {
            "sample_id": label([sample for sample, _, _, _ in blocks]),
            "frame": label([frame for _, frame, _, _ in blocks]),
            "noise": label([torch.full_like(frame, noise) for _, frame, noise, _ in blocks]),
            "phase": label([torch.full_like(frame, int(phase)) for _, frame, _, phase in blocks]),
        }
        video_tokens = 2 * video_sample.numel()
        segments = (SegmentRange("video", 0, video_tokens), SegmentRange("action", video_tokens, total + pad))
        return TokenLayout(segments=segments, labels=pairs(labels))


@lru_cache(maxsize=16)
def _step_plan(layout_spec: ChunkWindowLayout, video_shape: tuple[int, ...], action_shape: tuple[int, ...],
               chunk: int, window: int, device: torch.device) -> tuple[TokenLayout, Tensor]:
    """Host layout and on-device structural mask of one step shape; cached across steps."""
    with torch.device("cpu"):
        layout = layout_spec.build(video_shape, action_shape, chunk=chunk)
    on_device = TokenLayout(segments=layout.segments,
                            labels=tuple((key, value.to(device)) for key, value in layout.labels))
    return layout, layout_spec.visibility(window).evaluate(on_device)
