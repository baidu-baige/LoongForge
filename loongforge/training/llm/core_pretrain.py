# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""LoongForge's dense GPT recipe for Megatron's training entry point."""

from argparse import Namespace
from contextlib import ExitStack
from functools import partial

from megatron.core.enums import ModelType
from megatron.core.utils import unwrap_model
from megatron.training import get_timers, pretrain
from megatron.training.argument_utils import (
    gpt_config_from_args,
    gpt_data_config_from_args,
    pretrain_cfg_container_from_args,
)
from megatron.training.callbacks import Callback, CallbackContext
from megatron.training.config import PretrainConfigContainer
from megatron.training.global_vars import set_args, set_run_config
from megatron.training.losses import build_loss_func
from pretrain_gpt import forward_step, get_embedding_ranks, train_valid_test_datasets_provider

from loongforge.engines.megatron.utils.global_vars import get_tokenizer, set_loongforge_extra_global_vars
from loongforge.engines.megatron.utils.runtime import (
    add_checkpoint_tools_to_path,
    format_memory_stats,
    ignore_qwen3_te_extra_state,
    is_hf_checkpoint,
)


class _LoongForgeCallbacks(Callback):
    def __init__(self, args: Namespace, config: PretrainConfigContainer, load_hf: bool):
        self.args = args
        self.config = config
        self.load_hf = load_hf

    def on_setup_start(self, context: CallbackContext) -> None:
        self.config.data.bind_tokenizer(get_tokenizer())

    def on_data_init_start(self, context: CallbackContext) -> None:
        if not self.load_hf:
            return

        add_checkpoint_tools_to_path()
        from mcore_bridge.checkpoint.hf_checkpoint_loader import load_hf_checkpoint_online

        self.args.convert_pp_layout = self.config.model.transformer.pipeline_model_parallel_layout
        with ExitStack() as hooks:
            for model in unwrap_model(context.model):
                hook = model.register_load_state_dict_post_hook(ignore_qwen3_te_extra_state)
                hooks.callback(hook.remove)
            load_hf_checkpoint_online(context.model, context.optimizer, context.scheduler, self.args)

    def on_train_step_start(self, context: CallbackContext) -> None:
        args = self.args
        get_timers().set_show_detail_log(
            args.log_detail and args.timing_log_level < 1 and (context.train_state.iteration + 1) % args.detail_log_interval == 0
        )

    def on_train_end(self, context: CallbackContext) -> None:
        get_timers().set_show_detail_log(False)

    def on_log(self, context: CallbackContext) -> None:
        if self.args.log_memory_stats:
            context.log_fragments.append(format_memory_stats())


class CoreGPTPretrainer:
    """Build the community run from the merged LoongForge recipe arguments."""

    def __init__(self, train_args: Namespace):
        self.train_args = train_args

    def train(self) -> None:
        args = self.train_args
        set_loongforge_extra_global_vars(args)
        config = pretrain_cfg_container_from_args(
            args, gpt_config_from_args(args), data_cfg=gpt_data_config_from_args(args)
        )
        load_hf = False
        if is_hf_checkpoint(args.load):
            from megatron.training.checkpointing import checkpoint_exists

            # The bridge reads args.load; the native checkpoint loader handles MCore only.
            config.checkpoint.load = None
            load_hf = not checkpoint_exists(config.checkpoint.pretrained_checkpoint)
            if load_hf:
                if args.use_megatron_fsdp:
                    raise ValueError("HF checkpoint loading requires --use-megatron-fsdp to be disabled.")
                config.checkpoint.pretrained_checkpoint = None
                config.checkpoint.exit_on_missing_checkpoint = False
        set_args(args)
        set_run_config(config)

        train_valid_test_datasets_provider.is_distributed = True
        pretrain(
            config,
            train_valid_test_datasets_provider,
            ModelType.encoder_or_decoder,
            partial(forward_step, loss_func=build_loss_func(config)),
            get_embedding_ranks=get_embedding_ranks,
            callbacks=[_LoongForgeCallbacks(args, config, load_hf)],
            build_tokenizer=False,
        )
