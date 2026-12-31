# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""L0 geometry: the single source of token-grid arithmetic (Lane A).

Signatures and invariants follow ``docs/design/mot_layer_interfaces.zh-CN.md``
§3.1; the field list follows ``mot_spec_config.zh-CN.md`` §3.3 (the two have
already been reconciled).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch import Tensor

__all__ = ["GeometrySpec"]


def _exact_div(numerator: int, denominator: int, *, what: str) -> int:
    """Exact division; a non-exact division raises at construction time.

    Silently truncating would push a wrong grid size into every downstream
    shape instead of failing where the bad config was written.

    Args:
        numerator: Dividend from the pixel-to-token chain.
        denominator: Divisor, must be positive.
        what: Human-readable name of the division, used in the error message.

    Returns:
        The exact quotient.

    Raises:
        ValueError: If ``denominator`` is not positive or the division is not
            exact.
    """
    if denominator <= 0:
        raise ValueError(
            f"GeometrySpec.{what}: divisor must be positive, got {denominator}"
        )
    if numerator % denominator != 0:
        raise ValueError(
            f"GeometrySpec.{what}: {numerator} is not divisible by "
            f"{denominator}. Every division along the chain "
            f"`pixel -> VAE -> latent -> patch` must be exact"
        )
    return numerator // denominator


@dataclass(frozen=True)
class GeometrySpec:
    """The single source of token-grid arithmetic.

    Responsibility: collapse the chain "pixel frame -> VAE compression ->
    latent grid -> patch -> tokens per frame -> sequence length -> alignment
    padding" into one object. No arithmetic expression from that chain may
    appear anywhere outside this class.

    Invariants:
      - every derived quantity is a property, never a stored field, so there
        is never a second copy of the truth to drift;
      - every division along the chain must be exact; a non-exact one raises
        at construction time;
      - the class holds no tensors, so it is cheap to rebuild, hashable, and
        safe to put into a config fingerprint.
    """

    frame_height: int = 0               # Pixel frame height; 0 when num_frames=0.
    frame_width: int = 0                # Pixel frame width (kept separate
                                        # from height: inputs may be
                                        # non-square); 0 when num_frames=0.
    num_frames: int = 0                 # RGB frames in one causal VAE window.
                                        # 0 => no video chain (VLM-as-a-stream);
                                        # the static length then comes from
                                        # ``static_seq_len``.
    num_views: int = 1                  # Number of cameras. VPP2's
                                        # concat_multi_camera=horizontal => 2
    vae_spatial_stride: int = 16        # VAE spatial compression ratio; must
                                        # stay separate from the temporal one
    vae_temporal_stride: int = 4        # VAE temporal compression ratio
    latent_channels: int = 16           # VAE latent channel count. The video
                                        # stream's **own** share of the input
                                        # and output channels both take this
                                        # value --
                                        # ``HeadSpec("video_flow").output_width``
                                        # takes it as well, so both ends have
                                        # one source.
                                        # The current ``in_dim=36`` is not an
                                        # independent number:
                                        # 36 = 16 + 4(mask) + 16(condition
                                        # frame latent); the last two are the
                                        # channel counts of CHANNEL_CONCAT
                                        # conditions, declared by
                                        # ``ConditionSpec.width`` => this
                                        # field covers only the latent
                                        # itself, and the concatenated width
                                        # is a derived quantity
    patch_size: tuple[int, int, int] = (1, 2, 2)   # (t, h, w)
    action_horizon: int = 0             # Predicted action steps. 0 => this
                                        # model has no action stream
    action_video_freq_ratio: int = 1    # Action steps per video latent frame
    action_dim: int = 0                 # **Packed** width of the action
                                        # vector
                                        # = raw DoF x action_chunk_size
                                        # (VPP2 libero: 7 x 1 = 7).
                                        # Same role as latent_channels: the
                                        # action stream entry
                                        # ``action_encoder`` input width and
                                        # ``HeadSpec("action_flow")
                                        # .output_width`` both take this
                                        # value, one source for both ends.
                                        # 0 => this model has no action
                                        # stream (tied to action_horizon,
                                        # see __post_init__)
    align_to: int = 1                   # Sequence-length alignment
                                        # granularity (ownership still
                                        # undecided, master plan §10-1)
    static_seq_len: int | None = None   # Explicit static length of stream 0 for
                                        # a no-video geometry (num_frames=0);
                                        # must be None when has_video (the
                                        # length then comes from
                                        # ``padded_seq_len`` alone, INV-2)

    # Independently encoded latent frames prepended by the provider.
    prefix_latent_frames: int = field(default=0, kw_only=True, metadata={"yaml_overridable": False})

    @property
    def has_video(self) -> bool:
        """Whether this geometry describes a video frame chain.

        ``num_frames=0`` is the no-video state: the video-derived properties
        (``latent_grid``, ``patch_grid``, ``video_seq_len``, ``padded_seq_len``,
        ...) raise, and ``static_seq_len`` carries the static length of stream 0.
        """
        return self.num_frames > 0

    def __post_init__(self) -> None:
        if isinstance(self.num_frames, bool) or not isinstance(self.num_frames, int) or self.num_frames < 0:
            raise ValueError(
                f"GeometrySpec.num_frames must be a non-negative int, got {self.num_frames!r}"
            )
        video_fields = (
            "frame_height", "frame_width", "num_views", "vae_spatial_stride",
            "vae_temporal_stride", "latent_channels",
        )
        if self.has_video:
            for field_name in video_fields:
                value = getattr(self, field_name)
                if value <= 0:
                    raise ValueError(
                        f"GeometrySpec.{field_name} must be positive, got {value}"
                    )
            if self.static_seq_len is not None:
                raise ValueError(
                    "GeometrySpec.static_seq_len must be None when num_frames > 0: "
                    "a video geometry takes its static length from padded_seq_len (INV-2)"
                )
        else:
            for field_name in video_fields:
                value = getattr(self, field_name)
                if value < 0:
                    raise ValueError(
                        f"GeometrySpec.{field_name} must not be negative when "
                        f"num_frames=0, got {value}"
                    )
            if type(self.static_seq_len) is not int or self.static_seq_len <= 0:
                raise ValueError(
                    "GeometrySpec.static_seq_len must be a positive int when "
                    f"num_frames=0 (no video chain), got {self.static_seq_len!r}"
                )
            if self.prefix_latent_frames != 0:
                raise ValueError(
                    "GeometrySpec.prefix_latent_frames must be 0 when num_frames=0"
                )
        for field_name in ("action_video_freq_ratio", "align_to"):
            value = getattr(self, field_name)
            if value <= 0:
                raise ValueError(
                    f"GeometrySpec.{field_name} must be positive, got {value}"
                )
        if type(self.prefix_latent_frames) is not int or self.prefix_latent_frames < 0:
            raise ValueError("GeometrySpec.prefix_latent_frames must be a non-negative integer")
        if self.action_horizon < 0:
            raise ValueError(
                f"GeometrySpec.action_horizon must not be negative, got "
                f"{self.action_horizon}"
            )
        if self.action_dim < 0:
            raise ValueError(
                f"GeometrySpec.action_dim must not be negative, got "
                f"{self.action_dim}"
            )
        # Both action fields must be set or unset together: horizon without
        # dim leaves the action stream with no entry and no head; dim without
        # horizon builds a stream with zero tokens.
        if (self.action_horizon == 0) != (self.action_dim == 0):
            raise ValueError(
                f"GeometrySpec: action_horizon={self.action_horizon} and "
                f"action_dim={self.action_dim} must both be 0 or both be "
                "positive. The first is the action stream's token count, the "
                "second is its entry/exit width"
            )
        if len(self.patch_size) != 3 or any(p <= 0 for p in self.patch_size):
            raise ValueError(
                f"GeometrySpec.patch_size must be three positive integers "
                f"(t, h, w), got {self.patch_size!r}"
            )
        # Force the whole chain's exactness checks now: errors must surface at
        # construction time, not at the first property access.
        if self.has_video:
            _ = self.patch_grid
        _ = self.num_chunks

    # ---- Derived quantities: all properties, never recomputed elsewhere ----

    def _require_video(self, what: str) -> None:
        if not self.has_video:
            raise ValueError(
                f"GeometrySpec.{what} requires a video chain, but num_frames=0 "
                "(no-video geometry); stream 0's static length is static_seq_len"
            )

    def latent_frames_for(self, num_frames: int) -> int:
        """Count latent frames for one causal VAE call, excluding any prefix.

        The first frame is encoded on its own. Each subsequent group of
        ``vae_temporal_stride`` frames contributes one latent frame.
        """
        self._require_video("latent_frames_for")
        if type(num_frames) is not int or num_frames < 1:
            raise ValueError("VAE clip frame count must be a positive integer")
        return 1 + _exact_div(num_frames - 1, self.vae_temporal_stride,
                              what="(num_frames - 1) / vae_temporal_stride")

    @property
    def window_latent_frames(self) -> int:
        """Latent frames from the window alone, excluding any separately encoded prefix."""
        self._require_video("window_latent_frames")
        return self.latent_frames_for(self.num_frames)

    @property
    def latent_grid(self) -> tuple[int, int, int]:
        """Full video grid (t, h, w) after the provider joins the prefix and window.

        ``num_views`` acts on the width axis: multiple cameras are
        concatenated along width (VPP2's ``concat_multi_camera: horizontal``).

        Returns:
            The (t, h, w) latent grid sizes.
        """
        self._require_video("latent_grid")
        return (
            self.prefix_latent_frames + self.window_latent_frames,
            _exact_div(self.frame_height, self.vae_spatial_stride,
                       what="frame_height / vae_spatial_stride"),
            _exact_div(self.frame_width * self.num_views, self.vae_spatial_stride,
                       what="frame_width × num_views / vae_spatial_stride"),
        )

    @property
    def patch_grid(self) -> tuple[int, int, int]:
        """The grid (t, h, w) after patchification, i.e. tokens per axis."""
        self._require_video("patch_grid")
        latent = self.latent_grid
        axis_names = ("t", "h", "w")
        return tuple(  # type: ignore[return-value]
            _exact_div(latent[i], self.patch_size[i],
                       what=f"latent_grid[{axis_names[i]}] / "
                            f"patch_size[{axis_names[i]}]")
            for i in range(3)
        )

    @property
    def tokens_per_frame(self) -> int:
        """Tokens in one latent frame = patch_grid[1] x patch_grid[2]."""
        self._require_video("tokens_per_frame")
        _, h, w = self.patch_grid
        return h * w

    @property
    def video_seq_len(self) -> int:
        """Total tokens of the video stream (unaligned) = prod(patch_grid)."""
        self._require_video("video_seq_len")
        t, h, w = self.patch_grid
        return t * h * w

    @property
    def padded_seq_len(self) -> int:
        """Length rounded up to ``align_to``; padded slots get is_padding=True.

        This is the **single source of static shape** (master plan INV-2):
        CUDA graph capture requires the sequence length to be identical across
        steps, so the length may only come from here, never from the data.
        """
        self._require_video("padded_seq_len")
        return math.ceil(self.video_seq_len / self.align_to) * self.align_to

    @property
    def num_chunks(self) -> int:
        """Action chunk count = action_horizon / action_video_freq_ratio.

        The single source of the chunk label and one piece of interface I2. A
        non-exact division raises at construction time.
        """
        if self.action_horizon == 0:
            return 0
        return _exact_div(self.action_horizon, self.action_video_freq_ratio,
                          what="action_horizon / action_video_freq_ratio")

    def build_labels(self) -> dict[str, Tensor]:
        """Build the token labels for this geometry, consumed by ``TokenLayout``.

        Returns:
            A dict with these keys:
              frame  [L] int   which latent frame the token belongs to
              row    [L] int   patch row index (used by spatial-locality rules)
              col    [L] int   patch column index
              is_padding [L] bool  whether the slot exists only for alignment

        Note that stream_id / chunk / noise_level are **not** produced here: the
        stream_id label is attached by each stream, chunk is attached by the
        action stream using ``num_chunks``, and noise_level is attached by the
        L3 noising scheme. The geometry layer only supplies the **number** of
        chunks; it does not map chunks onto tokens.
        """
        self._require_video("build_labels")
        _, h, w = self.patch_grid
        real = self.video_seq_len
        total = self.padded_seq_len

        index = torch.arange(real, dtype=torch.long)
        frame = torch.full((total,), -1, dtype=torch.long)
        row = torch.full((total,), -1, dtype=torch.long)
        col = torch.full((total,), -1, dtype=torch.long)
        pad = torch.ones(total, dtype=torch.bool)

        # Flatten order = C order over (t, h, w), matching patchify's flatten
        frame[:real] = index // (h * w)
        row[:real] = (index // w) % h
        col[:real] = index % w
        pad[:real] = False
        return {"frame": frame, "row": row, "col": col, "is_padding": pad}
