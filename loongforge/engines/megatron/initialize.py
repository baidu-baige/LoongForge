# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Modified from Megatron-LM under the BSD 3-Clause License.
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

"""LoongForge initialization."""

import os
import logging

import torch

from megatron.core import mpu, tensor_parallel


from megatron.training.async_utils import init_persistent_async_worker
from megatron.training.argument_utils import core_transformer_config_from_args, gpt_config_from_args
from megatron.training.argument_utils import gpt_data_config_from_args, pretrain_cfg_container_from_args
from megatron.training.global_vars import (
    set_global_variables as set_megatron_global_variables,
)
from megatron.core.rerun_state_machine import (
    RerunDiagnostic,
    RerunErrorInjector,
    RerunMode,
    initialize_rerun_state_machine,
)

from megatron.training.initialize import (
    _initialize_distributed,
    _set_random_seed,
    _init_autoresume,
    _compile_dependencies,
    _initialize_tp_communicators,
)
from megatron.core.parallel_state import initialize_model_parallel
from megatron.core.process_groups_config import MultiModuleProcessGroupCollection, ProcessGroupCollection
from megatron.core.transformer import TransformerConfig

from loongforge.engines.megatron.utils.global_vars import get_tokenizer, set_loongforge_extra_global_vars
from loongforge.engines.megatron import get_model_config
from loongforge.models.catalog import LanguageModelFamilies
from loongforge.training import TrainingPhase


_ParallelStatesDict = {}
_ModuleProcessGroups = {}
_CurrentParallelStateModel = "defaults"
_DecoderTensorParallelSize = 1
_ImageEncoderDataParallelSize = 1
_VideoEncoderDataParallelSize = 1
_AudioEncoderDataParallelSize = 1
_NumMicroBatchesPerDecoderDP = 1
_NumRealMicroBatchesPerDecoderDP = 1
_NumEncodeRounds = 1
_ModelSize = 1

def get_model_size():
    """Return the model parallel size."""
    return _ModelSize


def get_module_process_groups() -> MultiModuleProcessGroupCollection:
    """Return the process groups created for the decoder and local encoders."""
    return MultiModuleProcessGroupCollection(_ModuleProcessGroups.copy(), language_model_module_name="text_decoder")

def get_num_micro_batches_per_decoder_dp():
    """Return the number of micro-batches per decoder DP group
    and the number of encode rounds."""
    return _NumMicroBatchesPerDecoderDP, _NumEncodeRounds

def get_num_real_micro_batches_per_decoder_dp():
    """Return the number of real (non-mock) micro-batches per decoder DP group."""
    return _NumRealMicroBatchesPerDecoderDP

def is_mock_microbatch(microbatch_index: int) -> bool:
    """Return True if the given microbatch index corresponds to a mock (padding) microbatch."""
    return microbatch_index >= _NumRealMicroBatchesPerDecoderDP


def get_encoder_dp_size(name):
    """
    Get the data parallel size of the encoder.
    """
    if name == 'image_encoder':
        return _ImageEncoderDataParallelSize
    elif name == 'video_encoder':
        return _VideoEncoderDataParallelSize
    elif name == 'audio_encoder':
        return _AudioEncoderDataParallelSize
    else:
        raise ValueError(f'Unknown encoder type: {name}')

# Only module-local MCore state is switched. Teardown callbacks and other
# process-wide resources remain bound across encoder and decoder switches.
_MODULE_STATE_FIELDS = (
    "_TENSOR_MODEL_PARALLEL_GROUP",
    "_GTP_WEIGHT_REMAT_GROUP",
    "_GTP_WEIGHT_REMAT_GLOBAL_RANKS",
    "_WEIGHT_REPLICA_RANK_SETS",
    "_PIPELINE_MODEL_PARALLEL_GROUP",
    "_MODEL_PARALLEL_GROUP",
    "_EMBEDDING_GROUP",
    "_POSITION_EMBEDDING_GROUP",
    "_DATA_PARALLEL_GROUP",
    "_DATA_PARALLEL_GROUP_GLOO",
    "_TENSOR_AND_DATA_PARALLEL_GROUP",
    "_EXPERT_GTP_WEIGHT_REMAT_GROUP",
    "_EXPERT_GTP_WEIGHT_REMAT_GLOBAL_RANKS",
    "_EXPERT_MODEL_PARALLEL_GROUP",
    "_EXPERT_TENSOR_PARALLEL_GROUP",
    "_EXPERT_TENSOR_AND_MODEL_PARALLEL_GROUP",
    "_EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP",
    "_EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP_WITH_EGTP",
    "_EXPERT_DATA_PARALLEL_GROUP",
    "_EXPERT_DATA_PARALLEL_GROUP_GLOO",
    "_INTRA_PARTIAL_EXPERT_DATA_PARALLEL_GROUP",
    "_INTRA_PARTIAL_EXPERT_DATA_PARALLEL_GROUP_GLOO",
    "_INTER_PARTIAL_EXPERT_DATA_PARALLEL_GROUP",
    "_EXPERT_DATA_PARALLEL_GROUP_WITH_GTP_REMAT",
    "_INTRA_PARTIAL_EXPERT_DATA_PARALLEL_GROUP_WITH_GTP_REMAT",
    "_MPU_EXPERT_MODEL_PARALLEL_WORLD_SIZE",
    "_MPU_EXPERT_MODEL_PARALLEL_RANK",
    "_MPU_EXPERT_TENSOR_PARALLEL_WORLD_SIZE",
    "_MPU_EXPERT_TENSOR_PARALLEL_RANK",
    "_VIRTUAL_PIPELINE_MODEL_PARALLEL_RANK",
    "_VIRTUAL_PIPELINE_MODEL_PARALLEL_WORLD_SIZE",
    "_MPU_TENSOR_MODEL_PARALLEL_WORLD_SIZE",
    "_MPU_PIPELINE_MODEL_PARALLEL_WORLD_SIZE",
    "_MPU_DATA_PARALLEL_WORLD_SIZE",
    "_MPU_DATA_PARALLEL_RANK",
    "_MPU_TENSOR_MODEL_PARALLEL_RANK",
    "_MPU_PIPELINE_MODEL_PARALLEL_RANK",
    "_EMBEDDING_GLOBAL_RANKS",
    "_POSITION_EMBEDDING_GLOBAL_RANKS",
    "_PIPELINE_GLOBAL_RANKS",
    "_DATA_PARALLEL_GLOBAL_RANKS",
    "_TENSOR_MODEL_PARALLEL_GLOBAL_RANKS",
    "_EXPERT_MODEL_PARALLEL_RANKS",
    "_MODEL_PARALLEL_GLOBAL_RANKS",
    "_CONTEXT_PARALLEL_GROUP",
    "_CONTEXT_PARALLEL_GLOBAL_RANKS",
    "_HIERARCHICAL_CONTEXT_PARALLEL_GROUPS",
    "_DATA_PARALLEL_GROUP_WITH_GTP_REMAT",
    "_DATA_PARALLEL_GROUP_WITH_CP_WITH_GTP_REMAT",
    "_INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP_WITH_GTP_REMAT",
    "_DATA_PARALLEL_GROUP_WITH_CP",
    "_DATA_PARALLEL_GROUP_WITH_CP_GLOO",
    "_DATA_PARALLEL_GLOBAL_RANKS_WITH_CP",
    "_INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP",
    "_INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP_GLOO",
    "_INTER_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP",
    "_TENSOR_AND_CONTEXT_PARALLEL_GROUP",
    "_TENSOR_AND_DATA_PARALLEL_GROUP_WITH_CP",
    "_INTRA_DISTRIBUTED_OPTIMIZER_INSTANCE_GROUP",
    "_GLOBAL_MEMORY_BUFFER",
)
_MODULE_STATE_MAPS = ("_DYNAMIC_DP_CP_GROUPS", "_DYNAMIC_TENSOR_DATA_CONTEXT_PARALLEL_GROUPS")


def destroy_model_parallel_group():
    """Unbind the active module without destroying its saved process groups."""
    for name in _MODULE_STATE_FIELDS:
        setattr(mpu, name, None)
    for name in _MODULE_STATE_MAPS:
        setattr(mpu, name, {})


def change_parallel_state(module_name):
    """
    Change the parallel state of the model to the state saved in _ParallelStatesDict
    """
    global _CurrentParallelStateModel
    if module_name == _CurrentParallelStateModel:
        return
    target = _ParallelStatesDict[module_name]
    if _CurrentParallelStateModel in _ParallelStatesDict:
        current = _ParallelStatesDict[_CurrentParallelStateModel]
        for name in current:
            current[name] = getattr(mpu, name)
    for name, value in target.items():
        setattr(mpu, name, value)
    _CurrentParallelStateModel = module_name

def save_parallel_state(module_name):
    """
    Save the current parallel state of the model
    """
    state_snapshot = {
        name: getattr(mpu, name) for name in _MODULE_STATE_FIELDS + _MODULE_STATE_MAPS
    }

    # The gloo communication groups of image_encoder, video_encoder, and audio_encoder
    # are kept consistent with text_decoder.
    if module_name in ['image_encoder', 'video_encoder', 'audio_encoder']:
        for k in ["_DATA_PARALLEL_GROUP_GLOO", 
            "_EXPERT_DATA_PARALLEL_GROUP_GLOO", 
            "_INTRA_PARTIAL_EXPERT_DATA_PARALLEL_GROUP_GLOO",
            "_DATA_PARALLEL_GROUP_WITH_CP_GLOO",
            "_INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP_GLOO"]:
                state_snapshot[k] = _ParallelStatesDict["text_decoder"][k]

    _ParallelStatesDict.setdefault(module_name, {}).update(state_snapshot)

def create_parallel_state(
        module_name, 
        tp_size=0, 
        enable_encoder_hetero_dp=False,
        enable_full_hetero_dp=False):
    """
    Create the parallel state of the model and save it
    """
    if tp_size == 0:
        tp_size = _DecoderTensorParallelSize
    assert tp_size <= _DecoderTensorParallelSize and _DecoderTensorParallelSize % tp_size == 0
    destroy_model_parallel_group()

    if enable_encoder_hetero_dp:
        assert tp_size == 1, f"encoder_tp_size must be 1 when enable_encoder_hetero_dp is True, but got {tp_size}"
        if module_name == "image_encoder":
            global _ImageEncoderDataParallelSize
            _ImageEncoderDataParallelSize = _DecoderTensorParallelSize // tp_size
        elif module_name == "video_encoder":
            global _VideoEncoderDataParallelSize
            _VideoEncoderDataParallelSize = _DecoderTensorParallelSize // tp_size
        elif module_name == "audio_encoder":
            global _AudioEncoderDataParallelSize
            _AudioEncoderDataParallelSize = _DecoderTensorParallelSize // tp_size

    if enable_full_hetero_dp:
        assert tp_size == 1, f"encoder_tp_size must be 1 when enable_full_hetero_dp is True, but got {tp_size}"

    _ModuleProcessGroups[module_name] = initialize_model_parallel(
        tensor_model_parallel_size=tp_size,
        pipeline_model_parallel_size=1,
        virtual_pipeline_model_parallel_size=None,
        use_sharp=False,
        context_parallel_size=1,
        expert_model_parallel_size=1,
        nccl_communicator_config_path=None,
        distributed_timeout_minutes=30,
        order="tp-cp-ep-dp-pp")
    save_parallel_state(module_name)

logger = logging.getLogger(__name__)


def initialize_loongforge_megatron(
    args,
    allow_no_cuda=False,
    skip_mpu_initialization=False,
    get_embedding_ranks=None,
    get_position_embedding_ranks=None,
    store=None,
):
    """Set global variables, initialize distributed, and
    set autoresume and random seeds.
    `allow_no_cuda` should not be set unless using megatron for cpu only
    data processing. In general this arg should not be set unless you know
    what you are doing.
    Returns a function to finalize distributed env initialization
    (optionally, only when args.lazy_mpu_init == True)
    """
    if not allow_no_cuda:
        # Make sure cuda is available.
        assert torch.cuda.is_available(), "Megatron requires CUDA."

    if args.async_save and args.use_persistent_ckpt_worker:
        init_persistent_async_worker(args.rank, 'forkserver')

    set_loongforge_extra_global_vars(args, build_tokenizer=True)
    from .parser import parse_args_from_config

    parse_args_from_config(args)
    model_config = get_model_config()
    vision = getattr(model_config, "image_encoder", None)
    if getattr(vision, "match_vision_tp2", False):
        from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
            _enable_te_native_workspace_starvation,
        )

        if (
            vision.tensor_model_parallel_size not in (1, 2)
            or vision.params_dtype != torch.bfloat16
            or vision.normalization != "RMSNorm"
            or vision.fp8 or vision.fp4 or vision.tp_comm_overlap
            or not vision.gradient_accumulation_fusion
        ):
            raise ValueError("match_vision_tp2 requires TP1/2 BF16 RMSNorm, fused wgrad and no TP overlap")
        # Pin TE before the first GEMM. Changing the local patch count otherwise changes split-K.
        _enable_te_native_workspace_starvation()
    transformer_config = getattr(model_config, 'foundation', model_config)
    if not isinstance(transformer_config, TransformerConfig):
        transformer_config = core_transformer_config_from_args(args)
    if transformer_config.max_seq_length_per_sample is None:
        transformer_config.max_seq_length_per_sample = args.seq_length
    gpt_pretrain = args.training_phase == TrainingPhase.PRETRAIN and args.model_family in LanguageModelFamilies.names()
    run_config = pretrain_cfg_container_from_args(
        args,
        gpt_config_from_args(args, config=transformer_config),
        data_cfg=gpt_data_config_from_args(args) if gpt_pretrain else None,
    )
    set_megatron_global_variables(args, run_config, build_tokenizer=False)
    if gpt_pretrain:
        run_config.data.bind_tokenizer(get_tokenizer())

    # set logging level
    setup_logging(args)

    # init rerun state
    def state_save_func():
        return {
            "rng_tracker_states": tensor_parallel.get_cuda_rng_tracker().get_states()
        }

    def state_restore_func(state_dict):
        if state_dict["rng_tracker_states"]:
            tensor_parallel.get_cuda_rng_tracker().set_states(
                state_dict["rng_tracker_states"]
            )

    initialize_rerun_state_machine(
        state_save_func=state_save_func,
        state_restore_func=state_restore_func,
        mode=RerunMode(args.rerun_mode),
        error_injector=RerunErrorInjector(
            error_injection_rate=args.error_injection_rate,
            error_injection_type=RerunDiagnostic(args.error_injection_type),
        ),
        result_rejected_tracker_filename=args.result_rejected_tracker_filename,
    )

    # torch.distributed initialization
    def finish_mpu_init():
        """torch.distributed initialization"""

        decoder_groups = _initialize_distributed(
            get_embedding_ranks,
            get_position_embedding_ranks,
            store,
            model_config=transformer_config,
            num_distributed_optimizer_instances=run_config.ddp.num_distributed_optimizer_instances,
            expert_num_distributed_optimizer_instances=run_config.ddp.expert_num_distributed_optimizer_instances,
        )
        if decoder_groups is None:
            decoder_groups = ProcessGroupCollection.use_mpu_process_groups()
        _ModuleProcessGroups['text_decoder'] = decoder_groups

        save_parallel_state('text_decoder')
        global _DecoderTensorParallelSize
        _DecoderTensorParallelSize = mpu.get_tensor_model_parallel_world_size()

        if args.enable_full_hetero_dp:
            assert args.context_parallel_size == 1, (
                "Full Heterogeneous DP does not support Context Parallelism. "
                f"context_parallel_size must be 1, but got {args.context_parallel_size}"
            )
            world_size: int = torch.distributed.get_world_size()
            global _ModelSize
            _ModelSize = (
                args.tensor_model_parallel_size 
                * args.pipeline_model_parallel_size 
                * args.context_parallel_size
            )
            if world_size % _ModelSize != 0:
                raise RuntimeError(f"world_size ({world_size}) is not divisible by {_ModelSize}")
            data_parallel_size: int = world_size // _ModelSize
            global _NumMicroBatchesPerDecoderDP, _NumRealMicroBatchesPerDecoderDP, _NumEncodeRounds
            _NumRealMicroBatchesPerDecoderDP = args.global_batch_size // data_parallel_size
            assert _NumRealMicroBatchesPerDecoderDP >= 1, (
                f"_NumRealMicroBatchesPerDecoderDP ({_NumRealMicroBatchesPerDecoderDP}) "
                f"must be at least 1"
            )
            if _NumRealMicroBatchesPerDecoderDP < _ModelSize:
                _NumMicroBatchesPerDecoderDP = _ModelSize
            elif _NumRealMicroBatchesPerDecoderDP % _ModelSize != 0:
                _NumMicroBatchesPerDecoderDP = (
                    (_NumRealMicroBatchesPerDecoderDP + _ModelSize - 1) // _ModelSize * _ModelSize
                )
            else:
                _NumMicroBatchesPerDecoderDP = _NumRealMicroBatchesPerDecoderDP
            _NumEncodeRounds = _NumMicroBatchesPerDecoderDP // _ModelSize

        model_config = get_model_config()
        from megatron.training import print_rank_0
        print_rank_0(f"model_config: {model_config}")
        if hasattr(model_config, "image_encoder") and model_config.image_encoder is not None:
            create_parallel_state(
                'image_encoder', 
                model_config.image_encoder.tensor_model_parallel_size, 
                args.enable_encoder_hetero_dp,
                args.enable_full_hetero_dp
            )
        if hasattr(model_config, "video_encoder") and model_config.video_encoder is not None:
            create_parallel_state(
                'video_encoder', 
                model_config.video_encoder.tensor_model_parallel_size, 
                args.enable_encoder_hetero_dp,
                args.enable_full_hetero_dp
            )
        if hasattr(model_config, "audio_encoder") and model_config.audio_encoder is not None:
            create_parallel_state(
                'audio_encoder', 
                model_config.audio_encoder.tensor_model_parallel_size, 
                args.enable_encoder_hetero_dp,
                args.enable_full_hetero_dp
            )

        change_parallel_state('text_decoder')

        # Random seeds for reproducibility.
        if args.rank == 0:
            print("> setting random seeds to {} ...".format(args.seed))
        _set_random_seed(
            args.seed,
            args.data_parallel_random_init,
            args.te_rng_tracker,
            args.inference_rng_tracker,
            use_cudagraphable_rng=args.cuda_graph_impl != "none",
        )

        # Setup MoE aux loss scale value.
        if args.num_experts is not None:
            from megatron.core.transformer.moe.router import MoEAuxLossAutoScaler

            MoEAuxLossAutoScaler.set_loss_scale(torch.ones(1, device=torch.cuda.current_device()))

    if skip_mpu_initialization:
        return None

    if args.lazy_mpu_init:
        # TODO is this still a necessary option?
        args.use_cpu_initialization = True
        # delayed initialization of DDP-related stuff
        # We only set basic DDP globals
        mpu.set_tensor_model_parallel_world_size(args.tensor_model_parallel_size)
        # and return function for external DDP manager
        # to call when it has DDP initialized
        mpu.set_tensor_model_parallel_rank(args.rank)
        return finish_mpu_init
    else:
        # Megatron's MPU is the master. Complete initialization right away.
        finish_mpu_init()

        # Autoresume.
        _init_autoresume()

        # Compile dependencies.
        _compile_dependencies()

        if args.tp_comm_overlap:
            _initialize_tp_communicators(
                transformer_config,
                sequence_length=transformer_config.max_seq_length_per_sample,
                micro_batch_size=run_config.train.micro_batch_size,
                tp_comm_overlap_cfg=run_config.model.tp_comm_overlap_cfg,
            )

        # No continuation function
        return None


def setup_logging(args) -> None:
    """Sets the default logging level based on cmdline args and env vars.

    Precedence:
    1. Command line argument `--logging-level`
    2. Env var `MEGATRON_LOGGING_LEVEL`
    3. Default logging level (INFO)

    Returns: None
    """
    logging_level = None
    env_logging_level = os.getenv("MEGATRON_LOGGING_LEVEL", None)
    if env_logging_level is not None:
        logging_level = int(env_logging_level)
    if args.logging_level is not None:
        logging_level = args.logging_level

    if logging_level is not None:
        logger.info(f"Setting logging level to {logging_level}")
        logging.getLogger().setLevel(logging_level)
