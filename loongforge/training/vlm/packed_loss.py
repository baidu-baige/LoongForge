# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Document weighting for the default Omni VLM training loss."""

from collections import deque
from typing import Any

import torch
import torch.distributed as dist
from megatron.core.num_microbatches_calculator import get_num_microbatches
from megatron.core.pipeline_parallel.utils import PackedLossSequence

from loongforge.engines.megatron.get_loss_func import default_loss_func


_PACKED_SEQUENCE_KEYS = (
    "tokens",
    "labels",
    "attn_mask",
    "loss_mask",
    "position_ids",
)


def _document_keys(batch: dict[str, Any], count: int) -> list[str]:
    value = batch.get("__key__")
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError("Packed batch must contain one packed sample key.")
        value = value[0]
    if not isinstance(value, str):
        raise TypeError("Packed batch is missing its sample key.")
    keys = [part.strip() for part in value.split(",")]
    if len(keys) != count or any(not key for key in keys):
        raise ValueError("Packed sample keys do not match document boundaries.")
    return keys


def _document_image_counts(batch: dict[str, Any], count: int) -> list[int] | None:
    value = batch.get("num_tiles")
    if value is None:
        return None
    if torch.is_tensor(value):
        values = [int(item) for item in value.reshape(-1).tolist()]
    elif isinstance(value, (list, tuple)):
        values = [int(item) for item in value]
    else:
        return None
    return values if len(values) == count else None


def _split_packed_batch(batch: dict[str, Any]) -> list[dict[str, Any]] | None:
    bounds_tensor = batch.get("cu_lengths")
    if not torch.is_tensor(bounds_tensor) or bounds_tensor.ndim != 2:
        return None
    if bounds_tensor.size(0) != 1 or bounds_tensor.size(1) < 2:
        return None
    bounds = bounds_tensor[0].detach().cpu().tolist()
    count = len(bounds) - 1

    tokens = batch.get("tokens")
    if not torch.is_tensor(tokens) or tokens.ndim < 2 or tokens.size(0) != 1:
        return None
    sequence_length = int(tokens.size(-1))
    if int(bounds[0]) != 0 or int(bounds[-1]) != sequence_length:
        return None
    if any(int(left) >= int(right) for left, right in zip(bounds[:-1], bounds[1:])):
        return None
    if any(
        torch.is_tensor(batch[key]) and batch[key].shape[-1] != sequence_length
        for key in _PACKED_SEQUENCE_KEYS
        if key in batch and batch[key] is not None
    ):
        return None

    try:
        keys = _document_keys(batch, count)
    except (TypeError, ValueError):
        return None
    image_counts = _document_image_counts(batch, count)
    if image_counts is None:
        return None

    if batch.get("pixel_values_videos") is not None:
        video_grid = batch.get("video_grid_thw")
        if torch.is_tensor(video_grid) and video_grid.numel() > 0:
            return None
        videos = batch["pixel_values_videos"]
        if torch.is_tensor(videos) and not (videos.ndim == 2 and videos.shape == (1, 1)):
            return None

    images = batch.get("imgs")
    image_grid = batch.get("image_grid_thw")
    if sum(image_counts):
        if not torch.is_tensor(images) or not torch.is_tensor(image_grid):
            return None
        if image_grid.ndim != 2 or image_grid.shape[-1] != 3:
            return None
        if image_grid.shape[0] != sum(image_counts):
            return None
        patch_counts = image_grid.long().prod(dim=-1).detach().cpu().tolist()
        if images.shape[0] != sum(int(item) for item in patch_counts):
            return None
    else:
        image_grid = None

    documents = []
    image_offset = 0
    patch_offset = 0
    for index, key in enumerate(keys):
        start, stop = int(bounds[index]), int(bounds[index + 1])
        document = {
            "key": key,
            "length": stop - start,
            "num_tiles": image_counts[index],
        }
        for field in _PACKED_SEQUENCE_KEYS:
            value = batch.get(field)
            if value is not None:
                document[field] = value[..., start:stop].clone()

        image_count = image_counts[index]
        if image_count and image_grid is not None:
            grid_slice = image_grid[image_offset : image_offset + image_count]
            patch_count = int(grid_slice.long().prod(dim=-1).sum().item())
            document["image_grid_thw"] = grid_slice.clone()
            document["imgs"] = images[patch_offset : patch_offset + patch_count].clone()
            image_offset += image_count
            patch_offset += patch_count
        documents.append(document)

    return documents


def _combine_packed_documents(
    documents: list[dict[str, Any]], template: dict[str, Any]
) -> dict[str, Any]:
    lengths = [int(document["length"]) for document in documents]
    bounds = torch.tensor(
        [[0, *torch.tensor(lengths).cumsum(0).tolist()]],
        dtype=template["cu_lengths"].dtype,
        device=template["cu_lengths"].device,
    )
    result: dict[str, Any] = {}
    for field in _PACKED_SEQUENCE_KEYS:
        if field in template and template[field] is not None:
            result[field] = torch.cat([document[field] for document in documents], dim=-1)

    result["cu_lengths"] = bounds
    result["max_lengths"] = torch.tensor(
        [max(lengths)],
        dtype=template["max_lengths"].dtype,
        device=template["max_lengths"].device,
    )
    result["__key__"] = [",".join(document["key"] for document in documents)]
    result["num_tiles"] = torch.tensor(
        [document["num_tiles"] for document in documents],
        dtype=template["num_tiles"].dtype
        if torch.is_tensor(template.get("num_tiles"))
        else torch.int32,
        device=template["num_tiles"].device
        if torch.is_tensor(template.get("num_tiles"))
        else None,
    )

    image_documents = [
        document for document in documents if "image_grid_thw" in document
    ]
    if image_documents:
        result["image_grid_thw"] = torch.cat(
            [document["image_grid_thw"] for document in image_documents], dim=0
        )
        result["imgs"] = torch.cat(
            [document["imgs"] for document in image_documents], dim=0
        )
    else:
        if template.get("image_grid_thw") is not None:
            result["image_grid_thw"] = template["image_grid_thw"][:0].clone()
        if template.get("imgs") is not None:
            result["imgs"] = template["imgs"][:0].clone()

    for field in ("pixel_values_videos", "video_grid_thw"):
        if field in template:
            result[field] = template[field]
    for field in ("__restore_key__", "__subflavors__", "__subflavor__"):
        if field in template:
            result[field] = template[field]
    return result


def _interleave_worker_packs(
    batches: list[dict[str, Any]],
    *,
    workers: int,
    packing_buffer_size: int,
    max_packed_tokens: int,
    num_images_expected: int,
) -> list[dict[str, Any]]:
    if workers <= 1 or packing_buffer_size <= 1:
        return batches
    if len(batches) < workers or len(batches) % workers:
        return batches

    ordered: list[dict[str, Any]] = []
    for group_start in range(0, len(batches), workers):
        group = batches[group_start : group_start + workers]
        split = [_split_packed_batch(batch) for batch in group]
        if any(documents is None for documents in split):
            return batches
        documents_by_pack = [documents for documents in split if documents is not None]
        if any(len(documents) != packing_buffer_size for documents in documents_by_pack):
            return batches

        stream = [
            documents_by_pack[worker][position]
            for position in range(packing_buffer_size)
            for worker in range(workers)
        ]
        candidate_packs = [
            stream[start : start + packing_buffer_size]
            for start in range(0, len(stream), packing_buffer_size)
        ]
        # Keep the original group if any candidate pack exceeds the loader's limits.
        if any(
            sum(document["length"] for document in documents) > max_packed_tokens
            or (num_images_expected > 0 and sum(document["num_tiles"] for document in documents) > num_images_expected)
            for documents in candidate_packs
        ):
            ordered.extend(group)
        else:
            ordered.extend(_combine_packed_documents(documents, group[0]) for documents in candidate_packs)
    return ordered


class PackedDocumentLossIterator:
    """Repack worker batches consistently and annotate loss-stage document counts."""

    def __init__(
        self, loader, dp_group: dist.ProcessGroup | None, *, max_packed_tokens: int, num_images_expected: int,
        num_workers=0, packing_buffer_size=0,
    ):
        self.loader = loader
        self.dp_group = dp_group
        self.num_workers = num_workers
        self.packing_buffer_size = packing_buffer_size
        self.max_packed_tokens = max_packed_tokens
        self.num_images_expected = num_images_expected
        self.pending = deque()

    def __iter__(self):
        return self

    def __next__(self):
        if not self.pending:
            microbatches = get_num_microbatches()
            batches = []
            docs = 0
            issue = None
            for _ in range(microbatches):
                try:
                    batch = next(self.loader)
                except StopIteration:
                    issue = "Packed VLM input ended before a complete training step."
                    break

                batches.append(batch)
                if self.dp_group is None:
                    continue

                bounds = batch["cu_lengths"]
                mask = batch["loss_mask"]
                if bounds.ndim != 2 or bounds.size(0) != 1 or bounds.size(1) < 2:
                    issue = "Packed VLM requires one cumulative boundary row per pack."
                else:
                    offsets = bounds[0]
                    if (
                        mask.ndim != 2 or mask.size(0) != 1
                        or offsets[0] != 0 or offsets[-1] > mask.size(1)
                        or (offsets[1:] <= offsets[:-1]).any()
                    ):
                        issue = "Packed VLM document boundaries must partition the loss mask in order."
                    elif mask[0, offsets[1:].long() - 1].any() or mask[0, offsets[-1]:].any():
                        issue = "Packed VLM loss mask supervises a document boundary or trailing padding."
                    else:
                        docs += offsets.numel() - 1

            counts = None
            if self.dp_group is not None:
                counts = torch.tensor([docs, int(issue is not None)], dtype=torch.int64)
                if self.dp_group.size() > 1:
                    if dist.get_backend(self.dp_group) == "nccl":
                        counts = counts.cuda()
                    dist.all_reduce(counts, group=self.dp_group)
                    counts = counts.cpu()
                if counts[1]:
                    raise ValueError(issue or "Another DP rank received invalid packed VLM input.")
            elif issue is not None:
                raise ValueError(issue)
            batches = _interleave_worker_packs(
                batches,
                workers=self.num_workers,
                packing_buffer_size=self.packing_buffer_size,
                max_packed_tokens=self.max_packed_tokens,
                num_images_expected=self.num_images_expected,
            )
            if counts is not None:
                batches = [dict(batch, step_document_count=counts[:1].clone()) for batch in batches]
            self.pending.extend(batches)
        return self.pending.popleft()

    def save_state(self):
        if self.pending:
            raise RuntimeError("VLM dataloader state can only be saved after consuming the complete step.")
        return self.loader.save_state()


def packed_document_loss(
    loss_mask, output_tensor, *, cu_lengths, step_document_count, dp_size,
):
    """Backpropagate equally over source documents and retain ordinary loss reporting."""
    offsets = cu_lengths.reshape(-1)
    if isinstance(output_tensor, (list, tuple)):
        if len(output_tensor) != offsets.numel() - 1:
            raise ValueError(
                "Packed token-loss sources must match the cumulative document boundaries."
            )
        reporting_input = torch.cat(
            [source.detach() for source in output_tensor], dim=1
        )
    else:
        reporting_input = output_tensor.detach()
    _, tokens, reporting = default_loss_func(loss_mask, reporting_input)

    if isinstance(output_tensor, (list, tuple)):
        offset_list = offsets.detach().cpu().tolist()
        document_count = step_document_count.reshape(())
        normalizer = (document_count.to(dtype=torch.float32) / dp_size).clamp_min(1)
        terms = []
        for source, start, stop in zip(
            output_tensor, offset_list[:-1], offset_list[1:], strict=True
        ):
            losses = source.reshape(-1).float()
            mask = loss_mask[..., start:stop].reshape(-1).float()
            doc_loss = torch.sum(torch.where(mask != 0, losses, 0.0) * mask)
            terms.append(doc_loss / mask.sum().clamp_min(1) / normalizer)
        return PackedLossSequence(terms), tokens.new_ones(()), reporting

    losses = output_tensor.reshape(-1).float()
    mask = loss_mask.reshape(-1)
    rows = torch.arange(mask.numel(), dtype=offsets.dtype, device=mask.device)
    doc_ids = torch.searchsorted(offsets[1:], rows, right=True)
    doc_tokens = mask.new_zeros(offsets.numel()).scatter_add_(0, doc_ids, mask)
    masked_losses = torch.where(mask.bool(), losses, 0.0)
    means = masked_losses / doc_tokens[doc_ids].clamp_min(1)
    # The legacy schedule and DDP still divide by microbatch and DP size.
    scale = (get_num_microbatches() * dp_size) / step_document_count.reshape(()).clamp_min(1)
    return means.sum() * scale, tokens.new_ones(()), reporting
