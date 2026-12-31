# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Modified from Megatron-LM under the BSD 3-Clause License.

"""Generic loss function"""

from loongforge.engines.megatron import get_args
import torch
import os
from megatron.core import mpu
import torch.distributed as dist


def _loss_ratio(loss_sum: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    # Protect only the division. Positive fractional weights must stay unchanged.
    return loss_sum / count.masked_fill(count == 0, 1)


def reduce_loss_for_logging(
    pairs: torch.Tensor, *, group: dist.ProcessGroup, average_per_microbatch: bool, skip_empty: bool
) -> torch.Tensor:
    """Reduce [loss sum, count] pairs without dropping a rank from the collective."""
    if skip_empty:
        # ChunkPipe can produce entire chunks of masked prompt tokens.
        valid = pairs[:, 1] > 0
        pairs = pairs.masked_fill(~valid[:, None], 0)

    if average_per_microbatch:
        # Ordinary SFT includes empty microbatches as zeros in its local mean.
        means = _loss_ratio(pairs[:, 0], pairs[:, 1])
        value = means.sum() / valid.sum().clamp_min(1) if skip_empty else means.mean()
        dist.all_reduce(value, group=group)
        return value / dist.get_world_size(group=group)

    # A locally empty rank must contribute (0, 0) until DP+CP reduction is complete.
    totals = pairs.sum(dim=0)
    dist.all_reduce(totals, group=group)
    return _loss_ratio(totals[0], totals[1])


def default_loss_func(
    loss_mask: torch.Tensor,
    output_tensor: torch.Tensor,
    loss_weight: torch.Tensor = None,
):
    """Loss function.

    Args:
        loss_mask (torch.Tensor): Used to mask out some portions of the loss
        output_tensor (torch.Tensor): The tensor with the losses

    Returns:
        the loss scalar for this micro-batch
        the integer count for Megatron, with empty slices contributing zero
        a dict containing reporting metrics on the loss and number of tokens across the data parallel ranks
    """
    args = get_args()

    losses = output_tensor.view(-1).float()
    loss_mask = loss_mask.view(-1).float()
    weights = loss_mask if loss_weight is None else loss_weight.view(-1)
    num_tokens = weights.sum().detach()
    if loss_weight is not None:
        # A fully masked slice contributes no weight, even with explicit weights.
        num_tokens = num_tokens.masked_fill(loss_mask.sum() == 0, 0)

    loss = torch.sum(losses * weights).masked_fill(num_tokens == 0, 0.0)
    if loss_weight is not None and args.loss_reduction_all_gather and args.context_parallel_size > 1:
        # Contribute the local count before sharing the mean denominator across ranks.
        dist.all_reduce(num_tokens, group=mpu.get_data_parallel_group(with_context_parallel=True))
        num_tokens = num_tokens / mpu.get_data_parallel_world_size(with_context_parallel=True)

    # Check individual rank losses are not NaN prior to DP all-reduce.
    if args.check_for_nan_in_loss_and_grad:
        global_rank = torch.distributed.get_rank()
        assert not loss.isnan(), (
            f"Rank {global_rank}: found NaN in local forward loss calculation. "
            f"Device: {torch.cuda.current_device()}, node: {os.uname()[1]}"
        )

    # Reduce loss for logging.
    reporting_loss = torch.cat([loss.clone().detach().view(1), num_tokens.view(1)])
    if args.legacy_reporting_loss_reduction:
        torch.distributed.all_reduce(reporting_loss, group=mpu.get_data_parallel_group())

    loss_reduced_dict = {'lm loss': reporting_loss}

    if args.variable_seq_lengths:
        # for variable seq length, we need to calculate the number of tokens on fly
        # model output tensor shape is [B, S, H]
        num_input_tokens = output_tensor.shape[0] * output_tensor.shape[1]
        input_tokens = torch.tensor(
            num_input_tokens, dtype=torch.int, device=output_tensor.device
        )
        # sum across all dp ranks
        torch.distributed.all_reduce(input_tokens, group=mpu.get_data_parallel_group())
        loss_reduced_dict["total_inputs"] = (
            input_tokens * args.context_parallel_size
        )
    num_tokens = torch.as_tensor(num_tokens, dtype=torch.int, device=num_tokens.device)

    return loss, num_tokens, loss_reduced_dict


def loss_func_internvl(
    loss_mask: torch.Tensor, loss_weight: torch.Tensor, output_tensor: torch.Tensor
):
    """Loss function.

    Args:
        loss_mask (torch.Tensor): Used to mask out some portions of the loss
        output_tensor (torch.Tensor): The tensor with the losses

    Returns:
        the loss scalar for this micro-batch
        the number of non-padded tokens in this microbatch
        a dict containing reporting metrics on the loss and number of tokens across the data parallel ranks
    """
    args = get_args()

    valid_mask = True
    if (loss_weight is not None and loss_weight.sum() == 0) or (loss_mask.sum() == 0):
        valid_mask = False
        output_tensor = output_tensor * 0.0  # skip update current microbatch

    losses = output_tensor.view(-1).float()  # [B, s]
    loss_mask = loss_mask.view(-1).float()  # [B * s]

    if loss_weight is not None:
        shift_weights = loss_weight.view(-1)
        shift_weights_sum = shift_weights.sum()
        if args.loss_reduction_all_gather:
            torch.distributed.all_reduce(
                shift_weights_sum,
                op=dist.ReduceOp.SUM,
                group=mpu.get_data_parallel_group(with_context_parallel=True),
            )
            shift_weights_sum = shift_weights_sum / mpu.get_data_parallel_world_size(
                with_context_parallel=True
            )
        loss = torch.sum(losses * shift_weights)
    else:
        loss = torch.sum(losses * loss_mask)

    # Check individual rank losses are not NaN prior to DP all-reduce.
    if args.check_for_nan_in_loss_and_grad:
        global_rank = torch.distributed.get_rank()
        assert not loss.isnan(), (
            f"Rank {global_rank}: found NaN in local forward loss calculation. "
            f"Device: {torch.cuda.current_device()}, node: {os.uname()[1]}"
        )

    # reduce loss for logging.
    if valid_mask:
        if loss_weight is not None:
            num_tokens = shift_weights_sum.clone().detach()
        else:
            num_tokens = loss_mask.sum().clone().detach()
    else:
        num_tokens = torch.tensor(1.0, device=output_tensor.device)

    reporting_loss = torch.cat([loss.clone().detach().view(1), num_tokens.view(1)])

    loss_reduced_dict = {'lm loss': reporting_loss if not args.legacy_reporting_loss_reduction
                         else reporting_loss[0] / num_tokens}

    if args.variable_seq_lengths:
        # for variable seq length, we need to calculate the number of tokens on fly
        # model output tensor shape is [B, S, H]
        num_input_tokens = output_tensor.shape[0] * output_tensor.shape[1]
        input_tokens = torch.tensor(
            num_input_tokens, dtype=torch.int, device=output_tensor.device
        )
        # sum across all dp ranks
        torch.distributed.all_reduce(input_tokens, group=mpu.get_data_parallel_group())
        loss_reduced_dict["total_inputs"] = (
            input_tokens * args.context_parallel_size
        )
    num_tokens = torch.as_tensor(num_tokens, dtype=torch.int, device=num_tokens.device)
    return loss, num_tokens, loss_reduced_dict
