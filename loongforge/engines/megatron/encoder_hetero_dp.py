# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Synchronize visual replicas that share a language tensor-parallel group."""

import torch


def defer_grad_sync(grad_sync_func, model_chunks):
    """Delay configured gradient reductions until encoder backward completes."""
    if grad_sync_func is None:
        return None, None
    callbacks = (
        grad_sync_func
        if isinstance(grad_sync_func, list)
        else [grad_sync_func] * len(model_chunks)
    )

    def ignore_grad_sync(_parameters):
        pass

    return callbacks, (
        [ignore_grad_sync] * len(model_chunks)
        if isinstance(grad_sync_func, list)
        else ignore_grad_sync
    )


def launch_grad_sync(callbacks, model_chunks):
    """Launch each deferred gradient reduction with its corresponding model chunk."""
    for callback, model_chunk in zip(callbacks, model_chunks, strict=True):
        callback(model_chunk.parameters())


def prepare_encoder_hetero_dp(model_chunks, args, tp_group, *, image_encoder_replicated):
    """Initialize TP1 replicas identically and sum gradients for split encoder work."""
    if (
        args.use_megatron_fsdp
        or args.use_torch_fsdp2
        or tp_group is None
        or tp_group.size() == 1
    ):
        return

    source = torch.distributed.get_global_rank(tp_group, 0)
    split_work = args.enable_encoder_hetero_dp or args.enable_full_hetero_dp
    with torch.no_grad():
        for chunk in model_chunks:
            for name, param in chunk.named_parameters():
                encoder_replica = image_encoder_replicated and "encoder_model.image_encoder." in name
                if not (encoder_replica or "encoder_model.image_projector." in name):
                    continue
                if encoder_replica:
                    # TE marks singleton TP linears as sharded. Count their gradients
                    # only once when clipping across the language TP group.
                    param.tensor_model_parallel = False
                torch.distributed.broadcast(param, src=source, group=tp_group)
                if split_work and param.requires_grad:
                    param.average_gradients_across_tp_domain = False
                    param.sum_gradients_across_tp_domain = True


def align_encoder_deepstack(embeddings, visual_mask, deepstack, group):
    """Give every rank in an encoder round the same optional tensor slots."""
    num_layers = len(deepstack) if deepstack is not None else 0
    counts = torch.tensor(
        [
            num_layers,
            -num_layers if num_layers else torch.iinfo(torch.long).min,
            int((visual_mask is not None) != bool(num_layers)),
        ],
        dtype=torch.long,
        device=embeddings.device,
    )
    torch.distributed.all_reduce(counts, op=torch.distributed.ReduceOp.MAX, group=group)
    depth, neg_min_depth, inconsistent = counts.tolist()
    if (depth and depth != -neg_min_depth) or inconsistent:
        raise ValueError("Heterogeneous encoder work requires a common DeepStack layout across the group.")
    if depth == 0:
        return None, None
    if visual_mask is None:
        visual_mask = embeddings.new_zeros(embeddings.shape[:-1], dtype=torch.bool)
        deepstack = [embeddings.new_empty((0, embeddings.shape[-1])) for _ in range(depth)]
    else:
        deepstack = [embed.to(dtype=embeddings.dtype) for embed in deepstack]
    return visual_mask, deepstack


def make_encoder_backward_hook(vit_contexts, group_id, source_rank, tp_group):
    """Retain this rank's input gradient and backward after the last decoder microbatch."""
    def hook(grad):
        ctx = vit_contexts[group_id]
        if tp_group.rank() == source_rank:
            ctx["grads"] = grad.clone()
        if source_rank == tp_group.size() - 1:
            def finish_encoder_backward():
                tensors, grads = [], []
                if ctx["local_embedding"].requires_grad:
                    tensors.append(ctx["local_embedding"])
                    grads.append(ctx["grads"])
                features = ctx["local_deepstack_visual_embeds"]
                if features is not None:
                    for feature, feature_grad in zip(
                        features, ctx["local_deepstack_visual_embeds_grads"], strict=True,
                    ):
                        if feature.requires_grad and feature.grad_fn is not None and feature_grad is not None:
                            tensors.append(feature)
                            grads.append(feature_grad)
                if tensors:
                    torch.autograd.backward(tensors, grads)
                del vit_contexts[group_id]

            # Other outputs from this graph can receive their grads after this hook.
            torch.autograd.Variable._execution_engine.queue_callback(finish_encoder_backward)

    return hook
