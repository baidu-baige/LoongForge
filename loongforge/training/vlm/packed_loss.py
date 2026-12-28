# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Document weighting for the default Omni VLM training loss."""

from collections import deque

import torch
import torch.distributed as dist
from megatron.core.num_microbatches_calculator import get_num_microbatches
from megatron.core.pipeline_parallel.utils import PackedLossSequence

from loongforge.engines.megatron.get_loss_func import default_loss_func


class PackedDocumentLossIterator:
    """Count source documents across a training step without changing Energon's packs."""

    def __init__(self, loader, dp_group: dist.ProcessGroup):
        self.loader = loader
        self.dp_group = dp_group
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
                    if batches:
                        issue = "Packed VLM input ended before a complete training step."
                    break

                batches.append(batch)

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

            counts = torch.tensor([docs, int(issue is not None), int(not batches)], dtype=torch.int64)
            dp_size = self.dp_group.size()
            if dp_size > 1:
                if dist.get_backend(self.dp_group) == "nccl":
                    counts = counts.cuda()
                dist.all_reduce(counts, group=self.dp_group)
                counts = counts.cpu()

            if counts[2] == dp_size:
                raise StopIteration
            if counts[1] or counts[2]:
                raise ValueError(issue or "Another DP rank received incomplete or invalid packed VLM input.")
            self.pending.extend(dict(batch, step_document_count=counts[:1].clone()) for batch in batches)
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
