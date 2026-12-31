# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Whole-image sharding on the language model's context parallel group.

The packed input is already replicated. Each projected row has exactly one
owner. Summing disjoint rows avoids padding every rank to the largest image
shard. No changes to attention, embeddings, checkpoint keys or DDP groups.
"""

from itertools import accumulate

import torch
import torch.distributed as dist


def validate_vision_image_parallel(args, model_config):
    """Reject incompatible schedules before the first pipeline send."""
    if args.tensor_model_parallel_size != 1 or args.micro_batch_size != 1:
        raise ValueError("Vision image parallelism requires TP=1 and micro-batch-size=1")
    unsupported = (
        "enable_encoder_hetero_dp",
        "enable_full_hetero_dp",
        "use_vit_dp_balance",
        "use_vlm_dp_balance",
        "virtual_pipeline_model_parallel_size",
        "overlap_moe_expert_parallel_comm",
        "enable_chunkpipe",
    )
    for name in unsupported:
        if getattr(args, name, False):
            raise ValueError(f"Vision image parallelism does not support {name}")
    vision = getattr(model_config, "image_encoder", None)
    adapter = getattr(model_config, "image_projector", None)
    if (
        getattr(vision, "model_type", None) != "rice_vit"
        or getattr(adapter, "model_type", None) != "qwen2_5_vl_adapter"
        or getattr(vision, "deepstack_visual_indexes", None)
    ):
        raise ValueError("Vision image parallelism requires RiceViT and the 2x2 MLP adapter")
    if any(getattr(component, mode, None) for component in (vision, adapter) for mode in ("fp8", "fp4")):
        raise ValueError("Vision image parallelism does not support FP8 or FP4 vision modules")
    if vision.hidden_dropout or vision.attention_dropout:
        raise ValueError("Vision image parallelism requires zero ViT dropout")


def _check_equal(value, group, name):
    """All ranks compare the same data and make the same decision."""
    value = value.contiguous().view(-1)
    gathered = value.new_empty(dist.get_world_size(group) * value.numel())
    dist.all_gather_into_tensor(gathered, value, group=group)
    rows = gathered.view(dist.get_world_size(group), -1)
    if not torch.equal(rows, rows[:1].expand_as(rows)):
        raise ValueError(f"CP ranks disagree on {name}. Check sampler, packing and preprocessing.")


def check_image_batch(group, image_inputs, video_inputs, ids, image_token_id, debug=False):
    """Check even text-only batches before ranks branch into different collectives."""
    images = image_inputs.get("images") if image_inputs is not None else None
    grid = image_inputs.get("image_grid_thw") if image_inputs is not None else None
    count = (ids == image_token_id).sum().item()
    header = ids.new_tensor(
        [
            int(image_inputs is not None),
            int(video_inputs is not None),
            ids.numel(),
            count,
            images.shape[0] if images is not None and images.ndim >= 2 else -1,
            images.numel() if images is not None else -1,
            grid.shape[0] if grid is not None and grid.ndim == 2 and grid.shape[1] == 3 else -1,
        ],
        dtype=torch.long,
    )
    _check_equal(header, group, "modality, token count or grid size")
    if video_inputs is not None:
        raise ValueError("Vision image parallelism supports image/text batches only")
    if debug:
        _check_equal(ids, group, "input IDs")
    if image_inputs is None:
        if count:
            raise ValueError("Image placeholders without image data")
        return
    if (
        images is None
        or images.ndim < 2
        or not images.numel()
        or grid is None
        or grid.ndim != 2
        or grid.shape[1] != 3
        or not grid.numel()
    ):
        raise ValueError("Expected nonempty image patches and image_grid_thw of shape [N,3]")
    _check_equal(grid.long(), group, "image_grid_thw")
    if count * 4 != images.shape[0]:
        raise ValueError(f"Got {count} image placeholders for {images.shape[0]} RiceViT patches")
    if debug:
        # Cheap, ordered pixel probe. Equal grids alone cannot detect swapped images.
        _check_equal(images.flatten()[::257].float(), group, "sampled pixels")


def image_partition(patches, size):
    """Stable longest-first placement by patch count, including one CLS per image."""
    loads = [0] * size
    owners = [[] for _ in range(size)]
    for i in sorted(range(len(patches)), key=lambda j: -patches[j]):
        rank = loads.index(min(loads))
        owners[rank].append(i)
        loads[rank] += patches[i] + 1
    return owners, loads


class _MergeProjectedRows(torch.autograd.Function):
    """Replicate ordered projected features, then route summed gradients to owners."""

    @staticmethod
    def forward(ctx, local, rows, total, group):
        ctx.group = group
        ctx.save_for_backward(rows)
        merged = local.new_zeros((total, local.shape[1]))
        merged.index_copy_(0, rows, local)
        dist.all_reduce(merged, op=dist.ReduceOp.SUM, group=group)
        return merged

    @staticmethod
    def backward(ctx, grad):
        (rows,) = ctx.saved_tensors
        # Every replica consumed the full output. The baseline accumulated
        # their contributions via DDP. Preserve that sum even for THD, where
        # _Select.backward has already replicated the embedding gradient.
        summed = grad.clone(memory_format=torch.contiguous_format)
        dist.all_reduce(summed, op=dist.ReduceOp.SUM, group=ctx.group)
        return summed.index_select(0, rows), None, None, None


def encode_images_parallel(encoder, projector, images, image_grid_thw, group, *, debug=False):
    """Run one local RiceViT + Adapter forward and return globally ordered rows."""
    rank, size = dist.get_rank(group), dist.get_world_size(group)
    grid = image_grid_thw.tolist()
    if not grid or any(t != 1 or h <= 0 or w <= 0 or h % 2 or w % 2 for t, h, w in grid):
        raise ValueError("RiceViT requires still images with even positive H and W grids")
    if getattr(encoder, "spatial_merge_size", 2) != 2:
        raise ValueError("Only 2x2 spatial merge is supported")
    patches = [t * h * w for t, h, w in grid]
    offsets = list(accumulate(patches, initial=0))
    if offsets[-1] != images.shape[0]:
        raise ValueError(f"Expected {offsets[-1]} patches but received {images.shape[0]}")
    owners, loads = image_partition(patches, size)
    selected = sorted(owners[rank])
    if debug and rank == 0:
        print(
            f"[vision-image-parallel] global_rank={dist.get_rank()} cp={size} "
            f"images={list(map(len, owners))} vit_tokens={loads} "
            f"projected_rows={offsets[-1] // 4}",
            flush=True,
        )
    if selected:
        local_images = torch.cat([images[offsets[i] : offsets[i + 1]] for i in selected])
        local_grid = image_grid_thw[selected]
        rows = torch.cat([torch.arange(offsets[i] // 4, offsets[i + 1] // 4, device=images.device) for i in selected])
    else:
        # Run the same modules and keep their gradient hooks alive. A single
        # 2x2 patch grid produces one discarded row, with zero gradient.
        local_images = images.new_zeros((4, *images.shape[1:]))
        local_grid = image_grid_thw.new_tensor([[1, 2, 2]])
        rows = torch.empty(0, dtype=torch.long, device=images.device)

    features, window_index, _ = encoder(local_images, image_grid_thw=local_grid)
    projected = projector(features, window_index)
    if not selected:
        projected = projected[:0]
    if projected.ndim != 2 or projected.shape[0] != rows.numel():
        raise ValueError(f"Expected {rows.numel()} local projected rows, got {projected.shape}")
    return _MergeProjectedRows.apply(projected, rows, offsets[-1] // 4, group)
