# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Pretraining-specific fields and current-view preprocessing."""

import math

import torch
import torch.nn.functional as F

from .internw0_delta_transform import InternW0KeyMappingTransform


class InternW0PretrainTransform(InternW0KeyMappingTransform):
    """Reuse the native video, text and VLM transform with canonical windows."""

    def __init__(self, model_cfg, data_cfg, fields, source):
        super().__init__(model_cfg, data_cfg, defer_vlm_online_encoding=True)
        self.fields = fields
        self.source = source
        encoder = model_cfg.action_vlm_encoder
        self.vlm_canvas = math.isqrt(encoder.max_pixels if encoder is not None else 65536)

    def _action(self, data):
        return {key: data[key] for key in ("action", "action_is_pad", "action_dim_is_pad", "action_mask")}

    def _proprio(self, data):
        return {key: data[key] for key in ("proprio", "proprio_dim_is_pad")}

    def _prompt(self, data):
        return self.source.prompt_template.format(task=data["task"])

    def _current_views(self, data):
        views = []
        for key in self.data_cfg.camera_keys:
            frame = data[key][2].clamp(0.0, 1.0)
            height, width = frame.shape[-2:]
            scale = min(self.vlm_canvas / height, self.vlm_canvas / width)
            size = (max(1, round(height * scale)), max(1, round(width * scale)))
            if size != (height, width):
                frame = F.interpolate(frame.unsqueeze(0), size=size, mode="bilinear", align_corners=False).squeeze(0)
            pad_h, pad_w = self.vlm_canvas - size[0], self.vlm_canvas - size[1]
            views.append(F.pad(frame, (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2)))
        return torch.stack(views).mul(255.0).round().to(torch.uint8)

    def apply(self, data):
        data = dict(data)
        data.update(self.fields(data, self.action_horizon))
        image_pad = data.get("image_is_pad")
        if image_pad is None:
            image_pad = data[f"{self.data_cfg.camera_keys[0]}_is_pad"]
        data["image_is_pad"] = torch.cat(
            (
                torch.as_tensor(image_pad[:2], dtype=torch.bool),
                data["state_is_pad"][:: self.geometry.action_video_freq_ratio],
            )
        )
        if self.vlm_width is not None:
            data["vlm_current_images"] = self._current_views(data)
            data["vlm_current_view_names"] = "|".join(self.source.camera_keys)
            data["vlm_current_view_is_pad"] = torch.zeros(len(self.source.camera_keys), dtype=torch.bool)
        output = super().apply(data)
        output["proprio_is_pad"] = data["proprio_is_pad"]
        output["dataset_name"] = self.source.name
        output["stats_group"] = self.source.stats_group
        return output
