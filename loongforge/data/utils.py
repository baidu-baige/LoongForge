# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""utils for sft"""

import logging
from collections import deque, defaultdict

from typing import TYPE_CHECKING, List, Optional, Union, Any, Type, Dict
import os
import torch
from torch.utils.data import DataLoader
from transformers.utils import PaddingStrategy

from datasets.distributed import split_dataset_by_node

from megatron.training.global_vars import get_run_config, get_train_state
from megatron.core import mpu, tensor_parallel, parallel_state
from megatron.core.packed_seq_params import PackedSeqParams

from megatron.training.datasets.data_samplers import MegatronPretrainingRandomSampler

from loongforge.engines.megatron import get_args, get_model_config, get_tokenizer
from loongforge.data import constants
from loongforge.models.catalog import LanguageModelFamilies
from loongforge.data.llm.sft_data_collator import DataCollatorForSupervisedDataset
from loongforge.data.llm.sft_dataset_config import PRESPLIT_SFT_FIELDS
from loongforge.engines.megatron.tokenizer import AutoTokenizerFromHF
from loongforge.engines.megatron.checkpointing import get_checkpoint_name, read_tracker_iteration


if TYPE_CHECKING:
    from datasets import Dataset, IterableDataset
logger = logging.getLogger(__name__)


######## utils for build dataset ########
def get_dataset_blend_from_list(
    dataset_names: Optional[List[str]],
) -> Optional[List[str]]:
    """get dataset from list"""
    if dataset_names is None:
        return None

    return [_dataset_name.strip() for _dataset_name in dataset_names]


def _cyclic_iter(iter):
    """cyclic iteration"""
    while True:
        for x in iter:
            yield x



def use_fixed_sft_data_length(args) -> bool:
    """Set physical data width independently of pipeline shape negotiation."""
    return not args.variable_seq_lengths or (
        getattr(args, "enable_chunkpipe", False)
        and (bool(getattr(args, "num_experts", None)) or getattr(args, "chunk_sizes", None) is not None)
    )


def build_sft_data_collator(
    cls: Type[DataCollatorForSupervisedDataset], **kwargs
) -> DataCollatorForSupervisedDataset:
    """build data collator for sft"""
    args = get_args()
    tokenizer = get_tokenizer()

    assert isinstance(
        tokenizer, AutoTokenizerFromHF
    ), f"Only support HFTokenizer for sft, but got {args.tokenizer_type}."

    pad_to_multiple_of = 1
    # When using sequence parallel, sequence will further be split by TP size
    # When using context parallel, sequence is split by CP size as well
    pad_to_multiple_of *= (
        args.tensor_model_parallel_size if args.sequence_parallel else 1
    )
    pad_to_multiple_of *= (
        (2 * args.context_parallel_size) if args.context_parallel_size > 1 else 1
    )

    # https://github.com/NVIDIA/TransformerEngine/blob/v2.4/transformer_engine/pytorch/utils.py#L425
    # https://github.com/NVIDIA/TransformerEngine/blob/main/transformer_engine/common/gemm/cublaslt_gemm.cu#L151
    pad_to_multiple_of *= 128 if args.fp8 else 1
    presplit_chunks = args.enable_chunkpipe and getattr(args, "sft_chunkpipe_mode", False)
    if presplit_chunks:
        pad_to_multiple_of = args.chunksize

    padding = (
        PaddingStrategy.MAX_LENGTH if use_fixed_sft_data_length(args) else PaddingStrategy.LONGEST
    )

    # When chunkpipe is enabled, all base chunks are already padded to chunksize.
    # If SFT chunkpipe + MTP is enabled, the collator temporarily strips bridge
    # tokens, pads only the base part to pad_to_multiple_of, then appends bridge
    # tokens back.
    max_length = args.chunksize if presplit_chunks else args.seq_length

    if presplit_chunks:
        kwargs["chunkpipe_base_length"] = args.chunksize
        kwargs["chunkpipe_mtp_num_layers"] = args.mtp_num_layers or 0

    data_collator = cls(
        tokenizer=tokenizer.hf_tokenizer(),
        label_pad_token_id=constants.IGNORE_INDEX,
        pad_to_multiple_of=pad_to_multiple_of,
        padding=padding,
        max_length=max_length,
        **kwargs,
    )
    return data_collator


class _IterableWithState:
    def __init__(self, dataloader):
        self.dataloader = dataloader
        self.step = 0
        self._iterator = iter(self.dataloader)

    def __iter__(self):
        return self

    def __next__(self):
        try:
            batch = next(self._iterator)
            self.step += 1
            return batch
        except StopIteration:
            self._iterator = iter(self.dataloader)
            # self.step = 0
            batch = next(self._iterator)
            self.step += 1
            return batch

    def save_state(self):
        """dataloader save state"""
        return {"step": self.step}

    def load_state(self, state):
        """dataloader load state"""
        target = state.get("step", 0)
        if target <= self.step:
            return
        for _ in range(target - self.step):
            next(self._iterator)
        self.step = target


class SavableCyclicIterator:
    """
    Cyclic iterator that:
      - exposes `.iterable` with save_state/load_state (via _IterableWithState)
      - yields batches infinitely
    Compatible with Megatron's maybe_save_dataloader_state().
    """

    def __init__(self, dataloader):
        self.iterable = _IterableWithState(dataloader)
        self._iterator = self._cyclic_iter(self.iterable)

    def _cyclic_iter(self, iterable_with_state):
        while True:
            for batch in iterable_with_state:
                yield batch

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._iterator)

    def save_state(self):
        """dataloader save state"""
        return self.iterable.save_state()

    def load_state(self, state):
        """dataloader load state"""
        return self.iterable.load_state(state)


class SavableCyclicIteratorWithPreprocessor:
    """
    Cyclic iterator that applies a preprocessor to each batch and supports
    save_state/load_state for checkpoint resumption.

    The preprocessor is applied after the _IterableWithState step counter
    increments, so each DataLoader batch = one step regardless of preprocessing.

    Compatible with Megatron's maybe_save_dataloader_state().
    """

    def __init__(self, dataloader, preprocessor=None):
        self.iterable = _IterableWithState(dataloader)
        self.preprocessor = preprocessor
        self._iterator = self._cyclic_iter(self.iterable)

    def _cyclic_iter(self, iterable_with_state):
        while True:
            for batch in iterable_with_state:
                if self.preprocessor is not None:
                    yield self.preprocessor(batch)
                else:
                    yield batch

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._iterator)

    def save_state(self):
        """dataloader save state"""
        return self.iterable.save_state()

    def load_state(self, state):
        """dataloader load state"""
        return self.iterable.load_state(state)


def build_savable_dataloader_iter(dataloader, preprocessor=None):
    """Build a savable cyclic iterator with optional preprocessor.

    If args.dataloader_save is set, returns a SavableCyclicIteratorWithPreprocessor
    that supports save_state/load_state for checkpoint resumption.
    Otherwise returns a plain cyclic generator (no state tracking).

    Also restores dataloader state from a previous checkpoint if applicable.

    Args:
        dataloader: PyTorch DataLoader to wrap.
        preprocessor: Optional callable applied to each batch.

    Returns:
        A cyclic iterator (savable or plain).
    """
    from loongforge.engines.megatron import get_args, print_rank_0

    args = get_args()

    # Use args.dataloader_save if set; fall back to args.save so VLA trainers
    # that set dataloader_save = args.save in _ensure_megatron_defaults still
    # work even when Megatron re-parses args after initialize_megatron().
    dl_save = getattr(args, "dataloader_save", None) or getattr(args, "save", None)
    dl_load = getattr(args, "load", None)

    if dl_save is not None:
        train_iter = SavableCyclicIteratorWithPreprocessor(dataloader, preprocessor=preprocessor)

        # Restore dataloader state when resuming from a checkpoint.
        # When --no-load-optim/--finetune resets get_train_state().iteration to 0, we cannot
        # rely on it to find the correct checkpoint directory. Instead, scan for
        # the latest checkpoint iteration that contains a dataloader state file.
        if dl_load is not None:

            dp_rank = mpu.get_data_parallel_rank()
            restored = False

            # Determine the checkpoint iteration using the same logic as
            # Megatron's load_checkpoint: read latest_checkpointed_iteration.txt.
            # This ensures the dataloader state matches the actually-loaded
            # model checkpoint, rather than blindly picking the largest iter.
            candidates = []
            iteration = getattr(args, "iteration", 0) or 0
            if iteration > 0:
                candidates.append(iteration)

            tracker_result = read_tracker_iteration(dl_load)
            if tracker_result is not None:
                tracker_iter, _ = tracker_result
                if tracker_iter not in candidates:
                    candidates.append(tracker_iter)

            # Prefer the latest iteration that has a dataloader state file.
            candidates.sort(reverse=True)
            for cand_iter in candidates:
                data_save_name = get_checkpoint_name(
                    dl_load,
                    cand_iter,
                    pipeline_rank=0,
                    basename=f"train_dataloader_dprank{dp_rank:03d}.pt",
                )
                if os.path.exists(data_save_name):
                    try:
                        dataset_state_dict = torch.load(data_save_name, map_location="cpu", weights_only=False)
                        train_iter.load_state(dataset_state_dict["dataloader_state_dict"])
                        print_rank_0(
                            f"Restored dataloader state from {data_save_name} "
                            f"(step={dataset_state_dict['dataloader_state_dict'].get('step', '?')})"
                        )
                        restored = True
                        break
                    except Exception as e:
                        print_rank_0(f"WARNING: Failed to restore dataloader state from {data_save_name}: {e}")

            if not restored:
                print_rank_0("No dataloader state found to restore, starting from scratch")
    else:
        def _preprocess_iter(dl_iter):
            for batch in dl_iter:
                if preprocessor is not None:
                    yield preprocessor(batch)
                else:
                    yield batch

        train_iter = _preprocess_iter(_cyclic_iter(dataloader))

    return train_iter

class ChunkPipeGroupBatchSampler:
    """Batch sampler that shuffles chunk groups while preserving intra-group order
    and aligning chunk groups to training step boundaries.

    In chunkpipe SFT, a long sequence is split into multiple consecutive chunks
    that must be yielded in order. Each chunk carries a `chunk_group_size` field
    indicating how many consecutive chunks belong to the same source sequence
    (1 for binpacked short-sequence chunks).

    All chunks of a long sequence must fall within the same training step
    (same gradient-accumulation window), because KV cache is carried between
    chunks and would be invalidated by a gradient update.

    This sampler:
      1. Scans the dataset to identify groups (consecutive chunks with the same group size).
      2. Shuffles groups for training randomness.
      3. Shards groups across data-parallel ranks via LPT multiway partition
         (whole groups, never split), balancing total chunk count per rank so
         that all ranks produce nearly the same number of complete steps.
      4. Schedules groups into fixed-capacity step windows (capacity = num_microbatches
         x micro_batch_size chunks) using FFD (first-fit decreasing) to maximize
         packing density, ensuring no group is split across step boundaries.
      5. Aligns the per-rank step count to the cross-rank minimum, so every rank
         yields the same number of micro-batches per epoch (required for
         collective-sync correctness under DDP).
      6. Yields one micro-batch at a time, keeping group members consecutive.
    """

    def __init__(
        self,
        dataset,
        total_samples,
        consumed_samples,
        micro_batch_size,
        data_parallel_rank,
        data_parallel_size,
        num_microbatches,
        seed=0,
        enable_synthesis=False,
    ):
        self.total_samples = total_samples
        self.consumed_samples = consumed_samples
        self.micro_batch_size = micro_batch_size
        self.data_parallel_rank = data_parallel_rank
        self.data_parallel_size = data_parallel_size
        self.num_microbatches = num_microbatches
        self.seed = seed
        # Heterogeneous-DP synthesis path: when attn_dp != expert_dp the
        # partitioner switches from LPT to `_equal_size_partition`, which
        # guarantees per-size group-count parity across DP ranks (required for
        # MoE All2All lockstep) and synthesizes virtual groups from the short
        # sequence pool when residuals trigger threshold rules.
        self.enable_synthesis = enable_synthesis

        # Step capacity in chunks: each step has num_microbatches micro-batches,
        # each micro-batch holds micro_batch_size chunks.
        self.step_capacity = num_microbatches * micro_batch_size

        # Build groups by scanning chunk_group_size
        self.groups = []
        idx = 0
        group_sizes = dataset["chunk_group_size"]
        max_group_size = 0
        while idx < total_samples:
            size = group_sizes[idx]
            if size < 1 or idx + size > total_samples or any(value != size for value in group_sizes[idx:idx + size]):
                raise ValueError(f"Invalid pre-split SFT group at dataset row {idx}.")
            self.groups.append(list(range(idx, idx + size)))
            max_group_size = max(max_group_size, size)
            idx += size

        assert max_group_size <= self.step_capacity, (
            f"Max chunk_group_size ({max_group_size}) exceeds step capacity "
            f"({self.step_capacity} = num_microbatches {num_microbatches} "
            f"x micro_batch_size {micro_batch_size}). "
            f"Increase global_batch_size or decrease seq_length/chunksize ratio."
        )

        # Pre-compute a stable usable-sample estimate for external consumers
        # that still inspect these attributes. Resume positioning below uses
        # the exact shuffled schedule of each epoch instead.
        dummy_buckets = self._lpt_partition(range(len(self.groups)))
        dummy_steps = self._schedule_buckets(dummy_buckets)
        self.usable_per_rank = len(dummy_steps) * self.step_capacity
        self.usable_total = self.usable_per_rank * self.data_parallel_size

        # Determine initial epoch and completed iteration offset for checkpoint
        # resume. ChunkPipe SFT only supports resuming from full training
        # iteration boundaries.
        self._epoch, self._resume_step_in_epoch = self._locate_resume_position(consumed_samples)

    def __len__(self):
        return self.total_samples

    def _lpt_partition(self, group_indices):
        """LPT (Longest Processing Time) multiway partition into DP buckets.

        Distributes the given group indices across `data_parallel_size` buckets
        such that the total chunk count per bucket is balanced. Largest groups
        are assigned first to the bucket with the smallest current load; ties
        are broken by bucket id for determinism. LPT guarantees
        `max_load - min_load <= max(group_size) <= step_capacity`, i.e. the
        cross-rank imbalance is bounded by one step window.

        All ranks run this locally and obtain the same assignment because the
        inputs (`self.groups` and `group_indices`) and the algorithm are
        deterministic — no collective communication is required.

        Args:
            group_indices: iterable of indices into self.groups.

        Returns:
            A slot list for each rank. Each slot initially wraps one source group.
        """
        buckets = [[] for _ in range(self.data_parallel_size)]
        loads = [0] * self.data_parallel_size
        sorted_indices = sorted(
            group_indices,
            key=lambda gi: (-len(self.groups[gi]), gi),
        )
        for gi in sorted_indices:
            r = min(range(self.data_parallel_size), key=lambda r: (loads[r], r))
            group = self.groups[gi]
            buckets[r].append(list(group))
            loads[r] += len(group)
        return buckets

    def _partition_groups(self, group_order):
        """Dispatch entry: choose LPT (homogeneous DP) or equal-size (synthesis)
        partition based on `self.enable_synthesis`.

        Both branches return per-rank slot lists. buckets[r] is the ordered
        list of slots assigned to rank r. Real slots wrap a single real group;
        synth slots stitch multiple short real groups into a virtual group of
        a target size, used only on the synthesis path.
        """
        if self.enable_synthesis:
            return self._equal_size_partition(group_order)
        return self._lpt_partition(group_order)

    def _equal_size_partition(self, group_order):
        """Heterogeneous-DP partition: per-size group-count parity across ranks.

        For each size class k:
          - The first q*D groups (q = N_k // D) are dealt round-robin to D
            ranks, giving each rank exactly q real slots of size k.
          - The remaining r = N_k % D residual groups are either:
              * dropped (default for low-residual classes), or
              * synthesized into (D - r) virtual slots stitched from groups
                in a global short-pool, so all D ranks receive a size-k slot.
                Synthesis is all-or-nothing per size class: if the short-pool
                cannot fill (D - r) virtual slots, the consumed pool material
                is returned and the r real residuals are dropped too.

        Sizes are processed in descending order so that long sequences (rare,
        high per-sample value) get first pick of the short-pool. Decisions
        are deterministic given the shuffled `group_order`, so all ranks
        compute identical buckets locally without collective communication.

        Args:
            group_order: iterable of group ids in shuffled order. Order
                determines which groups become quotient / residual / pool
                material per size class (deterministic, seeded per-epoch).

        Returns:
            A slot list for each of the D ranks.
        """
        D = self.data_parallel_size

        # Pool: size class -> deque of group ids, in shuffled order. All
        # groups start in the pool; size-k processing dequeues from pool[k]
        # (taking exactly N_k entries), and residual synthesis dequeues from
        # smaller-size pools.
        pool = defaultdict(deque)
        for gi in group_order:
            pool[len(self.groups[gi])].append(gi)

        buckets = [[] for _ in range(D)]
        # Per-size temporary slot lists; appended to buckets after the size
        # class is fully processed (so synthesis failures roll back cleanly
        # without leaving partial slots).
        for k in sorted(pool.keys(), reverse=True):
            queue_k = pool[k]
            N_k = len(queue_k)
            if N_k == 0:
                continue
            # N_k = q*D + r, where q is the number of complete round-robin cycles
            # and r is the residual group count (ranks that won't get a slot of this size).
            q, r = divmod(N_k, D)

            # 1. q*D quotient groups → round-robin to D ranks (q each).
            quotient_slots_per_rank = [[] for _ in range(D)]
            for _ in range(q):
                for d in range(D):
                    gid = queue_k.popleft()
                    grp = self.groups[gid]
                    quotient_slots_per_rank[d].append(
                        list(grp)
                    )

            if r == 0:
                for d in range(D):
                    buckets[d].extend(quotient_slots_per_rank[d])
                continue

            # 2. Residual decision.
            # must_synth: N_k < D (q==0) means fewer sequences of chunk size-k than DP ranks.
            # Without synthesis, all sequences of chunk size-k would be dropped; synthesize to avoid it.
            must_synth = (q == 0)
            # threshold_synth: if the residual count exceeds half of all size-k slots
            # (i.e., more than half of the groups would be dropped without synthesis), trigger synthesis.
            threshold_synth = (r / (q * D + r) > 0.5)

            if not (must_synth or threshold_synth):
                # Drop r residuals (don't return to pool — already labeled as
                # this size class and won't be reused at smaller k).
                for _ in range(r):
                    queue_k.popleft()
                for d in range(D):
                    buckets[d].extend(quotient_slots_per_rank[d])
                continue

            # 3. Synthesize (D - r) virtual slots of total length k each.
            target = D - r
            synth_slots, consumed = self._greedy_pack(pool, k, target,
                                                      exclude_size=k)
            if len(synth_slots) < target:
                # All-or-nothing rollback: return ingredients to pool, drop
                # the r real residuals as well. Quotient slots are kept.
                self._return_to_pool(pool, consumed)
                for _ in range(r):
                    queue_k.popleft()
                if must_synth:
                    logger.warning(
                        "[chunkpipe] size-%d class entirely dropped: "
                        "short-sequence pool insufficient to synthesize "
                        "%d virtual slots (got %d). Consider adding more "
                        "data or reducing data_parallel_size.",
                        k, target, len(synth_slots),
                    )
                for d in range(D):
                    buckets[d].extend(quotient_slots_per_rank[d])
                continue

            # 4. Inject the size class to all D ranks: r real + (D - r) synth.
            #    Rank-slot mapping is fixed by id (rank 0..r-1 → real,
            #    rank r..D-1 → synth) so all ranks compute identical bucket
            #    layouts locally.
            real_residuals = [queue_k.popleft() for _ in range(r)]
            for d in range(r):
                grp = self.groups[real_residuals[d]]
                quotient_slots_per_rank[d].append(
                    list(grp)
                )
            for i, comp_gids in enumerate(synth_slots):
                d = r + i
                quotient_slots_per_rank[d].append([
                    idx for gid in comp_gids for idx in self.groups[gid]
                ])

            for d in range(D):
                buckets[d].extend(quotient_slots_per_rank[d])

        return buckets

    def _greedy_pack(self, pool, length, count, exclude_size):
        """Greedy first-fit-decreasing pack: stitch (count) virtual groups
        whose component sizes sum exactly to `length`, drawing from `pool`.

        Each virtual group is built independently: for every slot we try
        size classes in descending order (within the < length range,
        excluding `exclude_size` to prevent self-feeding) and consume
        groups greedily until the running sum equals `length`. If the slot
        cannot be completed exactly, its locally-consumed groups are
        returned to the pool and the function returns immediately so the
        caller can perform an all-or-nothing rollback.

        Args:
            pool: Dict[size, deque[gid]] — global short-pool, mutated.
            length: target total chunk count of each virtual slot (== k).
            count: number of virtual slots to produce (== D - r).
            exclude_size: size class currently being processed; its pool is
                excluded as ingredient (the residuals from this class are
                what we're trying to pad).

        Returns:
            (synth_slots, consumed):
              synth_slots: List[List[gid]] of length <= count. Each inner
                list is the component gid sequence of a virtual slot.
              consumed: List[(size, gid)] — every gid consumed across all
                successfully-built slots, for caller rollback on failure.
        """
        synth_slots = []
        consumed = []

        sizes_desc = lambda: sorted(
            (k for k, dq in pool.items() if k != exclude_size and k < length and dq),
            reverse=True,
        )

        for _ in range(count):
            slot_components = []
            slot_consumed = []
            slot_sum = 0
            done = False
            while not done:
                progressed = False
                for sz in sizes_desc():
                    if sz > length - slot_sum:
                        continue
                    while pool[sz] and slot_sum + sz <= length:
                        gid = pool[sz].popleft()
                        slot_components.append(gid)
                        slot_consumed.append((sz, gid))
                        slot_sum += sz
                        progressed = True
                        if slot_sum == length:
                            done = True
                            break
                    if done:
                        break
                if not progressed:
                    break
            if slot_sum != length:
                # Cannot complete this virtual slot — return its ingredients
                # to the pool and abort. Caller decides rollback semantics.
                for sz, gid in reversed(slot_consumed):
                    pool[sz].appendleft(gid)
                return synth_slots, consumed
            synth_slots.append(slot_components)
            consumed.extend(slot_consumed)
        return synth_slots, consumed

    @staticmethod
    def _return_to_pool(pool, consumed):
        """Restore consumed ingredients back to the head of their size deque,
        preserving the original shuffled order so subsequent (smaller-k)
        size classes can re-attempt synthesis with the same material.
        """
        for sz, gid in reversed(consumed):
            pool[sz].appendleft(gid)

    def _get_epoch_aligned_steps(self, epoch):
        """Return aligned step count for the exact shuffled schedule of one epoch."""
        total_groups = len(self.groups)
        g = torch.Generator()
        g.manual_seed(self.seed + epoch)
        group_order = torch.randperm(total_groups, generator=g).tolist()
        buckets = self._partition_groups(group_order)
        return len(self._schedule_buckets(buckets))

    def _locate_resume_position(self, consumed_samples):
        """Locate resume epoch and completed step offset from consumed samples."""
        if consumed_samples <= 0:
            return 0, 0

        global_step_capacity = self.step_capacity * self.data_parallel_size
        assert consumed_samples % global_step_capacity == 0, (
            "SFT chunkpipe only supports resuming from an iteration checkpoint. "
            f"consumed_samples={consumed_samples} is not divisible by "
            f"global step capacity={global_step_capacity}."
        )

        completed_steps = consumed_samples // global_step_capacity
        epoch = 0
        while True:
            epoch_steps = self._get_epoch_aligned_steps(epoch)
            if completed_steps < epoch_steps:
                return epoch, completed_steps
            completed_steps -= epoch_steps
            epoch += 1

    def _schedule_buckets(self, buckets):
        """Keep only complete steps available on every data-parallel rank."""
        schedules = [self._schedule_step_aligned(bucket) for bucket in buckets]
        aligned_count = min(map(len, schedules))
        assert aligned_count > 0, (
            f"ChunkPipe sampler: 0 complete steps per epoch. "
            f"total_chunks={len(self.groups)}, step_capacity={self.step_capacity}, DP={self.data_parallel_size}.\n"
            f"Possible causes:\n"
            f"  1. Dataset too small (need at least {self.step_capacity * self.data_parallel_size} chunks total)\n"
            f"  2. --global-batch-size too large (reduces step_capacity={self.step_capacity})\n"
            f"Suggestion: add more data into dataset or reduce --global-batch-size."
        )
        return schedules[self.data_parallel_rank][:aligned_count]

    def _schedule_step_aligned(self, rank_slots):
        """First-fit decreasing over whole slots, with single rows filling gaps."""
        # FFD (first-fit decreasing): sort multi-chunk slots by size descending
        # so that large slots are placed first and small slots act as "glue"
        # to fill remaining capacity. Within-step order of slots does not
        # affect training correctness (gradients are accumulated across all
        # chunks in the step).
        multi_slots = deque(sorted(
            (s for s in rank_slots if len(s) > 1),
            key=lambda s: len(s), reverse=True,
        ))
        single_slots = deque(s for s in rank_slots if len(s) == 1)

        steps = []

        while multi_slots or single_slots:
            remaining = self.step_capacity
            step_indices = []

            # Phase 1: greedily place multi-chunk slots
            deferred = deque()
            while multi_slots:
                slot = multi_slots.popleft()
                slot_k = len(slot)
                if slot_k <= remaining:
                    step_indices.extend(slot)
                    remaining -= slot_k
                else:
                    deferred.append(slot)
            # Put back slots that didn't fit for future steps
            multi_slots = deferred

            # Phase 2: fill remaining slots with single-chunk slots
            while single_slots and remaining > 0:
                slot = single_slots.popleft()
                step_indices.extend(slot)
                remaining -= 1

            if len(step_indices) < self.step_capacity:
                # Under-filled step: drop and keep scheduling. Same termination
                # argument as before — every outer iteration consumes at least
                # one slot when multi_slots is non-empty.
                continue

            steps.append(step_indices)

        return steps

    def __iter__(self):
        total_groups = len(self.groups)

        # Shuffle groups deterministically — different seed per epoch
        g = torch.Generator()
        g.manual_seed(self.seed + self._epoch)
        group_order = torch.randperm(total_groups, generator=g).tolist()

        # Shard groups across DP ranks. Homogeneous DP (attn_dp == expert_dp)
        # → LPT multiway partition (load-balanced by chunk count). Heterogeneous
        # DP → equal-size partition with short-pool synthesis (per-size group
        # parity for MoE All2All lockstep). All ranks run the chosen partition
        # locally and obtain identical assignments without any collective.
        buckets = self._partition_groups(group_order)

        # Keep the same number of complete steps on all data-parallel ranks.
        my_steps = self._schedule_buckets(buckets)
        skip_steps = self._resume_step_in_epoch
        self._resume_step_in_epoch = 0
        for step in my_steps[skip_steps:]:
            for mb_start in range(0, len(step), self.micro_batch_size):
                self.consumed_samples += self.micro_batch_size * self.data_parallel_size
                yield step[mb_start:mb_start + self.micro_batch_size]

        # Epoch complete — next __iter__ call will use a different shuffle
        self._epoch += 1
        self._resume_step_in_epoch = 0


def _build_cylic_iterator(
    dataset: Union["Dataset", "IterableDataset"],
    consumed_samples: int,
    data_collator: DataCollatorForSupervisedDataset,
    *,
    evaluation: bool = False,
):
    """build data iterator for sft"""
    if dataset is None:
        return None

    args = get_args()

    _dataloader_kwargs = {}
    presplit_chunks = args.enable_chunkpipe and getattr(args, "sft_chunkpipe_mode", False)
    if args.sft_data_streaming:
        # split distributed dataset for streaming
        dataset = split_dataset_by_node(
            dataset=dataset,
            rank=mpu.get_data_parallel_rank(),
            world_size=mpu.get_data_parallel_world_size(),
        )

        dataset = dataset.shuffle(
            buffer_size=args.streaming_buffer_size,
            seed=args.seed,
        )

        _dataloader_kwargs = dict(
            batch_size=args.micro_batch_size,
        )
    else:
        # build distribued sampler for non-streaming dataset
        if presplit_chunks:
            if not PRESPLIT_SFT_FIELDS.issubset(dataset.column_names):
                raise ValueError(
                    "Pre-split SFT requires source group sizes and token counts. "
                    "Regenerate tokenized data with the current ChunkPipe format."
                )
            global_batch_size = (
                get_run_config().validation.eval_global_batch_size if evaluation else args.global_batch_size
            )
            num_microbatches = global_batch_size // (args.micro_batch_size * mpu.get_data_parallel_world_size())
            _batch_sampler = ChunkPipeGroupBatchSampler(
                dataset,
                total_samples=len(dataset),
                consumed_samples=consumed_samples,
                micro_batch_size=args.micro_batch_size,
                data_parallel_rank=mpu.get_data_parallel_rank(),
                data_parallel_size=mpu.get_data_parallel_world_size(),
                num_microbatches=num_microbatches,
                seed=args.seed,
                enable_synthesis=getattr(args, "chunkpipe_enable_synthesis", False),
            )
        else:
            _batch_sampler = MegatronPretrainingRandomSampler(
            dataset,
            total_samples=len(dataset),
            consumed_samples=consumed_samples,  # not support for streaming now!
            micro_batch_size=args.micro_batch_size,
            data_parallel_rank=mpu.get_data_parallel_rank(),
            data_parallel_size=mpu.get_data_parallel_world_size(),
            data_sharding=args.data_sharding,
        )

        _dataloader_kwargs = dict(
            batch_sampler=_batch_sampler,
            persistent_workers=True if args.num_workers > 0 else False,
        )

    dataloader = DataLoader(
        dataset,
        collate_fn=data_collator,
        num_workers=args.num_workers,
        pin_memory=True,
        **_dataloader_kwargs,
    )

    if args.dataloader_save is not None:
        base_iter = SavableCyclicIterator(dataloader)
    else:
        base_iter = iter(_cyclic_iter(dataloader))

    return base_iter


def build_sft_cyclic_iterators(
    train_ds: Optional[Union["Dataset", "IterableDataset"]],
    valid_ds: Optional[Union["Dataset", "IterableDataset"]],
    test_ds: Optional[Union["Dataset", "IterableDataset"]],
    data_collator: Optional[DataCollatorForSupervisedDataset],
):
    """build data iterators for sft"""
    args = get_args()
    train_iter = _build_cylic_iterator(
        train_ds, get_train_state().consumed_train_samples, data_collator
    )
    valid_iter = _build_cylic_iterator(
        valid_ds, 0 if args.skip_train else get_train_state().consumed_valid_samples, data_collator,
        evaluation=True,
    )
    test_iter = _build_cylic_iterator(test_ds, 0, data_collator, evaluation=True)
    return train_iter, valid_iter, test_iter


def build_full_hetero_encoder_data_iterator(
    dataset: "Dataset",
    consumed_samples: int,
    data_collator: DataCollatorForSupervisedDataset,
    pp_rank: int,
    tp_size: int,
    model_size: int,
    num_real_microbatch: int,
):
    """Build a DataLoader iterator for the encoder in full_hetero_dp mode.

    Uses EncoderStridedSampler to yield only microbatches assigned to this PP rank,
    avoiding unnecessary disk IO for microbatches handled by other ranks.
    """
    from loongforge.data.vlm.encoder_strided_sampler import EncoderStridedSampler

    args = get_args()
    batch_sampler = EncoderStridedSampler(
        dataset,
        total_samples=len(dataset),
        consumed_samples=consumed_samples,
        micro_batch_size=args.micro_batch_size,
        data_parallel_rank=mpu.get_data_parallel_rank(),
        data_parallel_size=mpu.get_data_parallel_world_size(),
        data_sharding=args.data_sharding,
        pp_rank=pp_rank,
        tp_size=tp_size,
        model_size=model_size,
        num_real_microbatch=num_real_microbatch,
    )
    dataloader = DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        collate_fn=data_collator,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=True if args.num_workers > 0 else False,
    )
    from loongforge.data.vlm.encoder_strided_sampler import PrefetchIterator
    from loongforge.engines.megatron.initialize import get_num_micro_batches_per_decoder_dp
    _, encoder_rounds = get_num_micro_batches_per_decoder_dp()
    prefetch_count = tp_size * encoder_rounds
    return PrefetchIterator(iter(_cyclic_iter(dataloader)), prefetch_count=prefetch_count)


######## utils for get_batch ########
def _get_position_ids(data: torch.Tensor):
    """create position ids"""
    current_device = data.device
    _, seq_length = data.shape

    position_ids = torch.arange(seq_length, dtype=torch.long, device=current_device)
    position_ids = position_ids.unsqueeze(0).expand_as(data)
    return position_ids


def _get_packed_position_ids(documents: torch.Tensor) -> torch.Tensor:
    """Count positions within each contiguous document in a packed row."""
    positions = _get_position_ids(documents)
    previous = torch.nn.functional.pad(documents[:, :-1], (1, 0))
    starts = positions.masked_fill(documents == previous, 0)
    return (positions - starts.cummax(dim=1).values).masked_fill(documents == 0, 0)


def _packed_next_token_mask(documents: torch.Tensor) -> torch.Tensor:
    next_documents = torch.nn.functional.pad(documents[:, 1:], (0, 1))
    return (documents > 0) & (documents == next_documents)


def _get_attention_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    """create attention mask"""
    args = get_args()
    current_device = attention_mask.device
    batch_size, seq_length = attention_mask.shape

    # Only used attn_mask when attn_mask_type in [padding, padding_causal, arbitrary] in TE
    # TODO: for multi-acceleator, maybe we should update attn_mask_type and attention_mask shape

    if args.context_parallel_size > 1:
        # Firstly, context parallel only support causal mask in TE now.
        # Secondly, when context-parallel is enabled, the input data is of a relatively long length,
        # and micro-batch-size does not need to be increased, nor padding occurs
        # create causal mask here, shape [B, 1, S, S].
        attention_mask = torch.tril(
            torch.ones(
                (batch_size, seq_length, seq_length),
                dtype=torch.long,
                device=current_device,
            )
        )
        attention_mask.unsqueeze_(1)
        attention_mask = (attention_mask < 0.5).bool()
    else:
        # create mask for te, shape [B, 1, 1, S]. attn_mask_type is padding_causal or causal.
        attention_mask.unsqueeze_(1).unsqueeze_(1)
        attention_mask = (attention_mask < 0.5).bool()

    return attention_mask


def _get_packed_sequence_params(
    attention_mask: torch.Tensor, *, preserve_padding: bool = False,
) -> PackedSeqParams:
    """create packed sequence params"""
    # assume micro_batch_size == 1
    assert attention_mask.shape[0] == 1, "attention_mask should be of shape [1, S]"

    packed_seq_params = PackedSeqParams()
    packed_seq_params.qkv_format = "thd"

    # calculate cu_seqlens_q
    # example: mask = [[1, 1, 2, 2, 2, 3, 3, 4, 5, 5, 5, 0, 0]]
    # expacted cu_seqlens_q = [0, 2, 5, 7, 8, 11, 13]
    max_num = attention_mask.max().item()
    reduced_mask = torch.bincount(attention_mask.view(-1), minlength=max_num + 1)
    reduced_mask = reduced_mask[1:].to(dtype=torch.int32, device=attention_mask.device)

    zero = torch.zeros(1, dtype=torch.int32, device=attention_mask.device)
    cu_seqlens = torch.cat((zero, reduced_mask.cumsum(dim=0, dtype=torch.int32)))
    if preserve_padding:
        if cu_seqlens.numel() == 1:
            cu_seqlens = torch.cat((cu_seqlens, zero))
        physical_offsets = cu_seqlens.clone()
        physical_offsets[-1] = attention_mask.shape[1]
        packed_seq_params.cu_seqlens_q_padded = physical_offsets
        packed_seq_params.cu_seqlens_kv_padded = physical_offsets
    else:
        cu_seqlens[-1] = attention_mask.shape[1]

    packed_seq_params.cu_seqlens_q = cu_seqlens
    packed_seq_params.cu_seqlens_kv = cu_seqlens  # just for self-attention
    packed_seq_params.max_seqlen_q = (cu_seqlens[1:] - cu_seqlens[:-1]).max().item()
    packed_seq_params.max_seqlen_kv = packed_seq_params.max_seqlen_q

    return packed_seq_params


def get_batch_on_this_tp_rank(data_iterator, *, allow_implicit_causal_mask: bool = False):
    """Get the TP batch, optionally omitting an all-valid padding mask."""
    args = get_args()
    tokenizer = get_tokenizer()

    if data_iterator is not None:
        data = next(data_iterator)
    else:
        data = None

    # broadcast required keys across tp
    required_keys = ["attention_mask"]
    if args.pipeline_model_parallel_size == 1:
        required_keys += ["input_ids", "labels"] + (
            ["loss_mask"] if not args.eod_mask_loss else []
        )

    elif mpu.is_pipeline_first_stage():
        required_keys.append("input_ids")

    elif mpu.is_pipeline_last_stage():
        required_keys += ["input_ids", "labels"] + (
            ["loss_mask"] if not args.eod_mask_loss else []
        )

    omit_attention_mask = False
    if (
        allow_implicit_causal_mask
        and data is not None
        and not args.packing_sft_data
        and args.context_parallel_size == args.tensor_model_parallel_size == 1
    ):
        # Check the source before broadcast to avoid synchronizing the device.
        mask = data["attention_mask"]
        omit_attention_mask = (
            mask.device.type == "cpu" and mask.ndim == 2 and mask.numel() > 0 and bool(mask.eq(1).all())
        )
    data_b = tensor_parallel.broadcast_data(required_keys, data, torch.int64)

    tokens = data_b.get("input_ids")
    position_ids = _get_position_ids(tokens) if tokens is not None else None

    labels = data_b.get("labels")
    if labels is not None:
        labels = torch.roll(labels, shifts=-1, dims=1)
        labels[:, -1] = constants.IGNORE_INDEX

    loss_mask = data_b.get("loss_mask")
    if loss_mask is not None:
        loss_mask = torch.roll(loss_mask, shifts=-1, dims=1)
        loss_mask[:, -1] = 0
    elif labels is not None:
        assert args.eod_mask_loss, "eod_mask_loss should be true here!"
        loss_mask = ((labels != constants.IGNORE_INDEX) & (labels != tokenizer.pad) & (labels != tokenizer.eos)).float()

    attention_mask = None
    packed_seq_params = None
    attention_mask_data = data_b["attention_mask"].long()
    if args.packing_sft_data:
        position_ids = _get_packed_position_ids(attention_mask_data) if tokens is not None else None
        if labels is not None:
            same_document = _packed_next_token_mask(attention_mask_data)
            labels.masked_fill_(~same_document, constants.IGNORE_INDEX)
            loss_mask.masked_fill_(~same_document, 0)
        packed_seq_params = _get_packed_sequence_params(
            attention_mask_data,
            preserve_padding=getattr(args, "model_family", None) == LanguageModelFamilies.GLM5_NEXT,
        )
    elif not omit_attention_mask:
        attention_mask = _get_attention_mask(attention_mask_data)

    batch = {
        "tokens": tokens,
        "labels": labels,
        "loss_mask": loss_mask,
        "position_ids": position_ids,
        "attention_mask": attention_mask,
        "packed_seq_params": packed_seq_params,
    }
    return batch


def get_batch_on_this_cp_rank(batch: Dict[str, Any]):
    """Slice batch input along sequence dimension into multiple chunks,
    which are parallelized across GPUs in a context parallel group.
    """
    cp_size = parallel_state.get_context_parallel_world_size()
    if cp_size > 1:
        packed_seq_params = batch.get('packed_seq_params', None)
        cp_rank = parallel_state.get_context_parallel_rank()
        # DSv4 CSA consumes a contiguous CP row partition (rank r owns global
        # rows [r * l_local, (r + 1) * l_local)), matching the Megatron-LM
        # cp_partition_mode='contiguous' contract. All other models keep TE's
        # zigzag (load-balanced) THD layout.
        model_config = get_model_config()
        cp_partition_mode = (
            'contiguous'
            if getattr(model_config, 'csa_compress_ratios', None) is not None
            else 'zigzag'
        )
        if packed_seq_params is not None:
            packed_seq_params.cp_partition_mode = cp_partition_mode
        for key, val in batch.items():
            if val is not None:
                if key == 'packed_seq_params':
                    batch[key] = val
                    continue
                seq_dim = 1 if key != 'attention_mask' else 2
                if packed_seq_params is not None and packed_seq_params.qkv_format == 'thd':
                    if cp_partition_mode == 'contiguous':
                        total_tokens = val.shape[seq_dim]
                        assert total_tokens % cp_size == 0, (
                            f"Contiguous CP slicing requires total_tokens="
                            f"{total_tokens} to be divisible by cp_size={cp_size}."
                        )
                        local_rows = total_tokens // cp_size
                        batch[key] = val.narrow(
                            seq_dim, cp_rank * local_rows, local_rows
                        ).contiguous()
                        continue
                    #assert get_accelerator_backend() == "NvidiaGpu", "Only NvidiaGPU supports packed_seq_params."
                    import transformer_engine_torch as tex
                    # assume cu_seqlens_q == cu_seqlens_kv
                    cu_seqlens_q = packed_seq_params.cu_seqlens_q
                    seq_idx_val = tex.thd_get_partitioned_indices(
                        cu_seqlens_q, val.shape[seq_dim], cp_size, cp_rank
                    )
                    batch[key] = val.index_select(seq_dim, seq_idx_val)
                else:
                    val = val.view(
                        *val.shape[0:seq_dim],
                        2 * cp_size,
                        val.shape[seq_dim] // (2 * cp_size),
                        *val.shape[(seq_dim + 1) :],
                    )
                    index = torch.tensor(
                        [cp_rank, (2 * cp_size - cp_rank - 1)], device="cpu", pin_memory=True
                    ).cuda(non_blocking=True)
                    val = val.index_select(seq_dim, index)
                    val = val.view(*val.shape[0:seq_dim], -1, *val.shape[(seq_dim + 2) :])
                    batch[key] = val

    return batch
