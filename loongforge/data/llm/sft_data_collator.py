# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""sft datacollator"""

from typing import TYPE_CHECKING, Optional, Union, Any, Sequence, Dict
from dataclasses import dataclass

import numpy as np
from transformers import DataCollatorForSeq2Seq
from transformers.utils import PaddingStrategy

import torch

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase
    from transformers.processing_utils import ProcessorMixin
    from transformers.utils import PaddingStrategy
    from loongforge.data.chat_templates.plugins.mm_plugin import MMPlugin


@dataclass
class DataCollatorForSupervisedDataset:
    """
    Data collator that will dynamically pad the inputs received, as well as the labels.
    """

    tokenizer: "PreTrainedTokenizerBase"
    model: Optional[Any] = None
    padding: Optional[Union[bool, str, "PaddingStrategy"]] = None
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None
    label_pad_token_id: int = -100
    return_tensors: str = "pt"
    chunkpipe_base_length: Optional[int] = None
    chunkpipe_mtp_num_layers: int = 0
    collator: object = None

    def __post_init__(self):

        self.collator = DataCollatorForSeq2Seq(
            self.tokenizer,
            model=self.model,
            label_pad_token_id=self.label_pad_token_id,
            pad_to_multiple_of=self.pad_to_multiple_of,
            padding=self.padding,
            max_length=self.max_length,
        )

    def __call__(self, features, return_tensors=None):
        if return_tensors is None:
            return_tensors = self.return_tensors

        # Extract chunk_group_size before HF collator (which doesn't recognize it).
        # It will be added back to the result dict after collation.
        chunk_group_sizes = None
        if features and "chunk_group_size" in features[0]:
            chunk_group_sizes = [f.pop("chunk_group_size") for f in features]

        # Same treatment for group_total_tokens (N_g, per-chunk) — consumed by
        # the SFT chunkpipe per-sample loss path.
        group_total_tokens = None
        if features and "group_total_tokens" in features[0]:
            group_total_tokens = [f.pop("group_total_tokens") for f in features]
        chunk_valid_lengths = None
        if features and "chunk_valid_length" in features[0]:
            chunk_valid_lengths = [f.pop("chunk_valid_length") for f in features]

        split_bridge = (
            features
            and self.chunkpipe_base_length is not None
            and self.chunkpipe_mtp_num_layers > 0
            and "input_ids" in features[0]
            and len(features[0]["input_ids"]) >= self.chunkpipe_base_length + self.chunkpipe_mtp_num_layers
        )
        bridge_inputs, bridge_labels, bridge_attention_masks, bridge_loss_masks = [], [], [], []
        if split_bridge:
            base_len = self.chunkpipe_base_length
            bridge_len = self.chunkpipe_mtp_num_layers
            for feature in features:
                bridge_inputs.append(feature["input_ids"][base_len:base_len + bridge_len])
                bridge_labels.append(feature["labels"][base_len:base_len + bridge_len])
                bridge_attention_masks.append(feature["attention_mask"][base_len:base_len + bridge_len])
                if "loss_mask" in feature:
                    bridge_loss_masks.append(feature["loss_mask"][base_len:base_len + bridge_len])
                    feature["loss_mask"] = feature["loss_mask"][:base_len]
                feature["input_ids"] = feature["input_ids"][:base_len]
                feature["labels"] = feature["labels"][:base_len]
                feature["attention_mask"] = feature["attention_mask"][:base_len]

        # padding loss mask here
        loss_mask = (
            [feature["loss_mask"] for feature in features]
            if "loss_mask" in features[0].keys()
            else None
        )

        if (
            loss_mask is not None
            and self.padding
            and self.padding != PaddingStrategy.DO_NOT_PAD
        ):
            max_loss_length = max(len(seq) for seq in loss_mask)
            if (
                self.padding == PaddingStrategy.MAX_LENGTH
                and self.max_length is not None
            ):
                max_loss_length = self.max_length
            if self.pad_to_multiple_of is not None:
                max_loss_length = (
                    (max_loss_length + self.pad_to_multiple_of - 1)
                    // self.pad_to_multiple_of
                    * self.pad_to_multiple_of
                )

            padding_side = self.tokenizer.padding_side
            for feature in features:
                if len(feature["loss_mask"]) < max_loss_length:
                    remainder = [0] * (max_loss_length - len(feature["loss_mask"]))
                    if isinstance(feature["loss_mask"], list):
                        if padding_side == "right":
                            feature["loss_mask"] += remainder
                        elif padding_side == "left":
                            feature["loss_mask"] = remainder + feature["loss_mask"]
                    else:
                        if padding_side == "right":
                            feature["loss_mask"] = np.concatenate(
                                [feature["loss_mask"], remainder]
                            ).astype(np.int64)
                        else:
                            feature["loss_mask"] = np.concatenate(
                                [remainder, feature["loss_mask"]]
                            ).astype(np.int64)

        # default only padding labels
        result = self.collator(features, return_tensors)

        if split_bridge:
            device = result["input_ids"].device
            result["input_ids"] = torch.cat(
                [result["input_ids"], torch.tensor(bridge_inputs, dtype=result["input_ids"].dtype, device=device)],
                dim=1,
            )
            result["labels"] = torch.cat(
                [result["labels"], torch.tensor(bridge_labels, dtype=result["labels"].dtype, device=device)],
                dim=1,
            )
            result["attention_mask"] = torch.cat(
                [
                    result["attention_mask"],
                    torch.tensor(bridge_attention_masks, dtype=result["attention_mask"].dtype, device=device),
                ],
                dim=1,
            )
            if loss_mask is not None:
                result["loss_mask"] = torch.cat(
                    [
                        result["loss_mask"],
                        torch.tensor(bridge_loss_masks, dtype=result["loss_mask"].dtype, device=device),
                    ],
                    dim=1,
                )

        # Add chunk_group_size back — needed by scheduler for chunkpipe SFT
        if chunk_group_sizes is not None:  
            result["chunk_group_size"] = torch.tensor(chunk_group_sizes, dtype=torch.long)

        if group_total_tokens is not None:
            result["group_total_tokens"] = torch.tensor(group_total_tokens, dtype=torch.long)
        if chunk_valid_lengths is not None:
            result["chunk_valid_length"] = torch.tensor(chunk_valid_lengths, dtype=torch.long)

        return result


@dataclass
class MultiModalDataCollatorForSupervisedDataset(DataCollatorForSupervisedDataset):
    """Multi-modal data collator"""

    processor: "ProcessorMixin" = None
    plugin: "MMPlugin" = None

    def __call__(self, features: Sequence[Dict[str, Any]]) -> Dict[str, "torch.Tensor"]:
        batch_images, batch_videos, batch_imglens, batch_vidlens, batch_seqlens = (
            [],
            [],
            [],
            [],
            [],
        )
        for feature in features:
            images = feature.pop("images", None) or []
            videos = feature.pop("videos", None) or []
            batch_images.extend(images)
            batch_videos.extend(videos)
            batch_imglens.append(len(images))
            batch_vidlens.append(len(videos))
            batch_seqlens.append(len(feature["input_ids"]))

        mm_inputs = self.plugin.get_mm_inputs(
            batch_images,
            batch_videos,
            batch_imglens,
            batch_vidlens,
            batch_seqlens,
            self.processor,
        )

        features: Dict[str, "torch.Tensor"] = super().__call__(features)

        # keys are named in transformers/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py
        if "pixel_values" in mm_inputs:
            features["images"] = mm_inputs.get("pixel_values")
            features["image_grid_thw"] = mm_inputs.get("image_grid_thw")
        if "pixel_values_videos" in mm_inputs:
            features["videos"] = mm_inputs.get("pixel_values_videos")
            features["video_grid_thw"] = mm_inputs.get("video_grid_thw")

        return features
