# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Complete packed SFT microbatches for Megatron's ChunkPipe decoder."""

from collections.abc import Iterator
from functools import partial

import torch

from megatron.core import tensor_parallel
from megatron.core.num_microbatches_calculator import get_num_microbatches
from megatron.core.transformer.chunkpipe import get_chunkpipe_source_loss_weight
from megatron.core.utils import get_attr_wrapped_model
from megatron.training.global_vars import get_run_config
from megatron.training.models.gpt import GPTModelBuilder

from loongforge.data.constants import IGNORE_INDEX
from loongforge.data.utils import (
    _get_packed_position_ids, _get_packed_sequence_params, _packed_next_token_mask,
    use_fixed_sft_data_length,
)
from loongforge.engines.megatron import get_tokenizer
from loongforge.engines.megatron.initialize import get_module_process_groups


def model_provider(pre_process=True, post_process=True, vp_stage=None):
    config = get_run_config().model
    groups = get_module_process_groups().get_language_model_collection()
    return GPTModelBuilder(config).build_model(groups, pre_process, post_process, vp_stage)


def prepare_packed_batch(raw, *, eod_mask_loss=False, pad_id=None, eod_id=None):
    """Shift one packed row without making a label span two documents."""
    if {"chunk_group_size", "group_total_tokens", "mtp_tokens"} & raw.keys():
        raise ValueError("Pre-split ChunkPipe SFT data requires source-group reconstruction. Use standard packed SFT rows.")

    tokens = raw["input_ids"]
    labels = raw["labels"]
    documents = raw["attention_mask"]
    if tokens.ndim != 2 or tokens.shape[0] != 1 or labels.shape != tokens.shape or documents.shape != tokens.shape:
        raise ValueError("ChunkPipe SFT expects input_ids, labels, and document IDs shaped [1, sequence].")
    valid = documents > 0
    document_ids = documents[valid].unique_consecutive()
    if not torch.equal(document_ids, torch.arange(1, document_ids.numel() + 1)):
        raise ValueError("ChunkPipe SFT requires consecutive document IDs starting at 1.")
    if (documents < 0).any() or not torch.equal(valid, (torch.arange(tokens.shape[1]) < valid.sum()).unsqueeze(0)):
        raise ValueError("ChunkPipe SFT requires right padding after the final document.")

    targets = torch.nn.functional.pad(labels[:, 1:], (0, 1), value=IGNORE_INDEX)
    loss_mask = _packed_next_token_mask(documents) & (targets != IGNORE_INDEX)
    if eod_mask_loss:
        loss_mask &= (targets != pad_id) & (targets != eod_id)
    else:
        loss_mask &= torch.nn.functional.pad(raw["loss_mask"][:, 1:], (0, 1)).bool()

    source_sizes = torch.zeros(document_ids.numel() + 1, dtype=torch.long)
    source_sizes.scatter_add_(0, documents.flatten(), loss_mask.flatten().long())
    return _prepared_batch(tokens, targets, documents, loss_mask, source_sizes[documents], torch.count_nonzero(source_sizes))


def _prepared_batch(tokens, targets, documents, loss_mask, source_tokens, source_count):
    return {
        "input_ids": tokens,
        "labels": targets.masked_fill(~loss_mask, 0),
        "loss_mask": loss_mask.long(),
        "attention_mask": documents,
        "position_ids": _get_packed_position_ids(documents),
        "source_tokens": source_tokens,
        "source_count": torch.as_tensor(source_count).reshape(1),
    }


def reconstruct_presplit_group(
    rows, *, chunksize, mtp_layers, seq_length, pad_id, eod_id, eod_mask_loss, fixed_width=True, pad_multiple=1,
):
    """Restore one source group in its first slot and leave its remaining slots empty."""
    size = len(rows)
    recorded_widths = [row.get("chunk_valid_length") for row in rows]
    if any(width is None for width in recorded_widths) and any(
        width is not None for width in recorded_widths
    ):
        raise ValueError("Mixed pre-split SFT rows with and without chunk_valid_length.")
    widths = []
    for row, width in zip(rows, recorded_widths, strict=True):
        if width is not None:
            widths.append(int(width.item()))
            continue
        if row["attention_mask"].ndim != 2 or row["attention_mask"].shape[0] != 1:
            raise ValueError("Legacy pre-split SFT rows require an attention mask shaped [1, sequence].")
        if row["attention_mask"].shape[1] < chunksize:
            raise ValueError("Legacy pre-split SFT rows are shorter than chunksize.")
        valid = row["attention_mask"][0, :chunksize] != 0
        valid_width = int(valid.sum().item())
        expected_valid = torch.arange(chunksize, device=valid.device) < valid_width
        if valid_width == 0 or not torch.equal(valid, expected_valid):
            raise ValueError("Legacy pre-split SFT rows require right-padded attention masks.")
        # Legacy long rows marked the full physical chunk valid, including a padded
        # tail. Keep that physical width: causal decoding of earlier valid tokens
        # is unchanged, and their tail labels and loss mask are already ignored.
        widths.append(valid_width)
    if not all(width == chunksize for width in widths[:-1]) or not 0 < widths[-1] <= chunksize:
        raise ValueError("Invalid logical lengths in a pre-split SFT source group.")
    # Legacy long groups marked the entire physical tail valid, even when its
    # padding reached past the configured maximum logical source length.
    attention_widths = widths.copy()
    overflow = sum(widths) - seq_length
    if overflow > 0 and size > 1 and recorded_widths[0] is None and overflow < widths[-1]:
        last = rows[-1]
        tail = slice(widths[-1] - overflow, widths[-1])
        if (
            not torch.all(last["input_ids"][:, tail] == pad_id)
            or not torch.all(last["labels"][:, tail] == IGNORE_INDEX)
            or ("loss_mask" in last and last["loss_mask"][:, tail].any())
        ):
            raise ValueError("Pre-split SFT source has non-padding tokens beyond the configured sequence length.")
        widths[-1] -= overflow
    if any(int(row["chunk_group_size"].item()) != size for row in rows) or sum(widths) > seq_length:
        raise ValueError("Pre-split SFT group size does not match the sampler or the configured sequence length.")
    recorded_tokens = rows[0]["group_total_tokens"]
    if any(not torch.equal(row["group_total_tokens"], recorded_tokens) for row in rows):
        raise ValueError("Pre-split SFT source token count changed within its group.")

    def join(key):
        return torch.cat([row[key][:, :width] for row, width in zip(rows, widths, strict=True)], dim=1)

    tokens = join("input_ids")
    targets = join("labels")
    documents = join("attention_mask")
    if size > 1 and not torch.all(documents == 1):
        raise ValueError("A multi-row SFT source group must contain one continuous document.")
    ids = documents.unique_consecutive()
    if not torch.equal(ids, torch.arange(1, ids.numel() + 1)):
        raise ValueError("Pre-split SFT requires consecutive document IDs starting at 1.")
    mask = targets != IGNORE_INDEX
    if eod_mask_loss:
        mask &= (targets != pad_id) & (targets != eod_id)
    else:
        mask &= join("loss_mask").bool()
        if mask.sum() != recorded_tokens.item():
            raise ValueError("Pre-split SFT source tokens do not match its supervised labels.")
    final = (documents != torch.nn.functional.pad(documents[:, 1:], (0, 1)))
    if mask[final].any():
        raise ValueError("A pre-split SFT label crosses a source document boundary.")
    source_tokens = mask.sum()

    bridge_fields = [("input_ids", tokens, pad_id), ("labels", targets, IGNORE_INDEX)]
    if not eod_mask_loss:
        bridge_fields.append(("loss_mask", join("loss_mask"), 0))
    offset = 0
    for row, width, attention_width in zip(rows, widths, attention_widths, strict=True):
        if row["input_ids"].shape != (1, chunksize + mtp_layers):
            raise ValueError("Pre-split SFT rows have a different base or MTP bridge width.")
        if not torch.all(row["attention_mask"][:, attention_width:] == 0):
            raise ValueError("Pre-split SFT tail and bridge must be marked as padding.")
        offset += width
        for key, joined, fill in bridge_fields:
            actual = row[key][:, chunksize:]
            expected = joined[:, offset:offset + mtp_layers]
            expected = torch.nn.functional.pad(expected, (0, mtp_layers - expected.shape[1]), value=fill)
            if not torch.equal(actual, expected):
                raise ValueError(f"Pre-split SFT {key} bridge does not match its source group.")

    width = tokens.shape[1]
    physical_width = seq_length if fixed_width else ((width + pad_multiple - 1) // pad_multiple) * pad_multiple
    padding = (0, physical_width - width)
    tokens = torch.nn.functional.pad(tokens, padding, value=pad_id)
    targets = torch.nn.functional.pad(targets, padding, value=IGNORE_INDEX)
    documents = torch.nn.functional.pad(documents, padding)
    mask = torch.nn.functional.pad(mask, padding)
    yield _prepared_batch(
        tokens, targets, documents, mask, source_tokens.expand_as(tokens), source_tokens.ne(0).long()
    )

    empty = tokens.new_zeros((1, seq_length if fixed_width else pad_multiple))
    for _ in rows[1:]:
        yield _prepared_batch(torch.full_like(empty, pad_id), empty, empty, empty.bool(), empty, 0)


def prepare_sft_iterator(iterator: Iterator | None, *, args, train: bool):
    """Attach the source count of the logical optimizer step before scheduling its rows."""
    if iterator is None:
        return None
    tokenizer = get_tokenizer()
    groups = get_module_process_groups().get_language_model_collection()

    def prepared_rows():
        if getattr(args, "sft_chunkpipe_mode", False):
            for first in iterator:
                size = int(first["chunk_group_size"].item())
                if size < 1:
                    raise ValueError("Pre-split SFT group size must be positive.")
                rows = [first, *(next(iterator) for _ in range(size - 1))]
                yield from reconstruct_presplit_group(
                    rows, chunksize=args.chunksize, mtp_layers=args.mtp_num_layers or 0,
                    seq_length=args.seq_length, pad_id=tokenizer.pad, eod_id=tokenizer.eos,
                    eod_mask_loss=args.eod_mask_loss, fixed_width=use_fixed_sft_data_length(args),
                    pad_multiple=args.tensor_model_parallel_size if args.sequence_parallel else 1,
                )
        else:
            for raw in iterator:
                yield prepare_packed_batch(raw, eod_mask_loss=args.eod_mask_loss, pad_id=tokenizer.pad, eod_id=tokenizer.eos)

    def batches():
        prepared = prepared_rows()
        if not train or args.calculate_per_token_loss:
            for batch in prepared:
                batch["global_source_count"] = batch["source_count"]
                batch["step_microbatches"] = torch.zeros(1, dtype=torch.long)
                yield batch
            return

        while True:
            microbatches = get_num_microbatches()
            rows = [next(prepared) for _ in range(microbatches)]
            count = torch.stack([row["source_count"] for row in rows]).sum().reshape(1)
            if groups.dp.size() > 1:
                if torch.distributed.get_backend(groups.dp) == "nccl":
                    count = count.cuda(non_blocking=True)
                torch.distributed.all_reduce(count, group=groups.dp)
                count = count.cpu()
            step_microbatches = torch.tensor([microbatches], dtype=torch.long)
            for row in rows:
                yield dict(row, global_source_count=count, step_microbatches=step_microbatches)

    return batches()


def forward_step(data_iterator, model, *, loss_func, source_weighted):
    groups = get_attr_wrapped_model(model, "pg_collection")
    raw = next(data_iterator) if groups.tp.rank() == 0 else None
    batch = tensor_parallel.broadcast_data(
        ["input_ids", "labels", "loss_mask", "attention_mask", "position_ids", "source_tokens",
         "source_count", "global_source_count", "step_microbatches"],
        raw,
        torch.long,
        tp_group=groups.tp,
    )
    loss_mask = batch["loss_mask"].float()
    documents = batch["attention_mask"]
    packed = _get_packed_sequence_params(documents, preserve_padding=True)
    if packed.max_seqlen_q == 0:
        # The no-token slot still has physical queries at rotary position zero.
        packed.max_seqlen_q = packed.max_seqlen_kv = 1
    padding_mask = documents == 0
    mtp_weight = None
    loss_kwargs = {}
    if source_weighted:
        source_tokens = batch["source_tokens"]
        mean_weight = source_tokens.clamp_min(1).reciprocal()
        if model.training:
            mtp_weight = get_chunkpipe_source_loss_weight(
                source_tokens, batch["global_source_count"], batch["step_microbatches"], groups.dp.size()
            ).masked_fill(source_tokens == 0, 0)
        loss_kwargs = {
            "source_mean_weight": mean_weight,
            "source_loss_weight": mtp_weight,
            "source_count": batch["source_count"],
        }
    output = model(
        batch["input_ids"], batch["position_ids"], None,
        labels=batch["labels"], loss_mask=loss_mask,
        packed_seq_params=packed, padding_mask=padding_mask, mtp_source_loss_weight=mtp_weight,
    )
    return output, partial(loss_func, loss_mask, **loss_kwargs)
