# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Loongforge Tokenizer"""

from typing import TYPE_CHECKING, Optional
from transformers import PretrainedConfig

from megatron.core.tokenizers import MegatronTokenizerBase
from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer as build_megatron_tokenizer
from megatron.training.argument_utils import tokenizer_config_from_args
from megatron.training.vocab_utils import calculate_padded_vocab_size

from loongforge.training import TrainingPhase
from loongforge.models import catalog
from loongforge.engines.megatron import print_rank_0

from .tokenization_hf import AutoTokenizerFromHF

if TYPE_CHECKING:
    from loongforge.data.chat_templates.template import ChatTemplate


def _update_tokenizer_with_template(
    args, tokenizer: AutoTokenizerFromHF, chat_template: "ChatTemplate"
):
    """
    Update tokenizer with chat template.
    
    Adapted from https://github.com/hiyouga/LlamaFactory/blob/v0.8.3/src/llamafactory/data/template.py#L341
    """
    stop_words = chat_template.stop_words
    if chat_template.replace_eos:
        assert stop_words, "EOS replacement requires stop words."

        _eos_token = tokenizer.hf_tokenizer().eos_token
        num_added = tokenizer.add_special_tokens({"eos_token": stop_words[0]})
        if _eos_token is None:
            print_rank_0(
                f"WARNING: tokenizer does not have an EOS token, setting to {stop_words[0]}, "
                f"and will add {num_added} new tokens to tokenizer.",
                args.rank,
            )
        else:
            print_rank_0(
                f"WARNING: tokenizer already has an EOS token, replace {_eos_token} with "
                f"{stop_words[0]}, and will add {num_added} new tokens to tokenizer.",
                args.rank,
            )

        stop_words = stop_words[1:]

    if tokenizer.eos is None:
        # set default eos token
        num_added = tokenizer.add_special_tokens({"eos_token": "<|endoftext|>"})
        print_rank_0(
            f"WARNING: tokenizer does not have an EOS token, setting to <|endoftext|>,"
            f" and will add {num_added} new tokens to tokenizer.",
            args.rank,
        )

    if tokenizer.pad is None:
        tokenizer.pad = tokenizer.eos
        print_rank_0(
            f"WARNING: tokenizer does not have a pad token, setting to eos token"
            f"({tokenizer.hf_tokenizer().pad_token}) (token id: {tokenizer.pad}).",
            args.rank,
        )

    if stop_words:
        num_added = tokenizer.add_special_tokens(
            dict(additional_special_tokens=stop_words),
            replace_additional_special_tokens=False,
        )
        print_rank_0(
            f"WARNING: add stop tokens ({','.join(stop_words)}) to tokenizer, "
            f" and will add {num_added} new tokens",
            args.rank,
        )


def build_tokenizer(
    args, chat_template: Optional["ChatTemplate"] = None
) -> MegatronTokenizerBase:
    """Build tokenizer and chat template if needed."""
    if args.tokenizer_type == "HFTokenizer":
        print_rank_0(f"> Loongforge building {args.tokenizer_type} tokenizer ...", args.rank)

        assert (
            args.hf_tokenizer_path is not None
        ), "HFTokenizer requires a tokenizer name or path."

        model_family = getattr(args, "model_family", None)
        tokenizer_kwargs = {}
        if model_family == catalog.LanguageModelFamilies.ERNIE5_5:
            # The fast tokenizer is self-contained; Transformers lacks the ERNIE HF model config.
            tokenizer_kwargs["config"] = PretrainedConfig()
        tokenizer = AutoTokenizerFromHF(
            name_or_path=args.hf_tokenizer_path,
            use_fast_tokenizer=args.use_fast_tokenizer,
            padding_side=args.padding_side,
            model_max_length=args.seq_length,
            split_special_tokens=args.split_special_tokens,
            **tokenizer_kwargs,
        )

        if args.additional_special_tokens is not None:
            added_tokens = tokenizer.add_special_tokens(
                dict(additional_special_tokens=args.additional_special_tokens),
                replace_additional_special_tokens=False,
            )
            print_rank_0(
                f"INFO: Added {added_tokens} additional special tokens, "
                f"include {args.additional_special_tokens}.",
                args.rank,
            )

        if args.training_phase == TrainingPhase.PRETRAIN:
            if tokenizer.eos is None:
                if model_family == catalog.LanguageModelFamilies.QWEN:
                    tokenizer.eos = tokenizer.tokenizer.eod_id

        elif chat_template is not None:
            # update the tokenizer with chat template
            _update_tokenizer_with_template(args, tokenizer, chat_template)

    else:
        tokenizer = build_megatron_tokenizer(tokenizer_config_from_args(args))

    # Add vocab size (if not already set from a checkpoint).
    if getattr(args, "padded_vocab_size", None) is None:
        ori_vocab_size = tokenizer.vocab_size
        if getattr(args, "vocab_size_in_config_file", None) is not None:
            ori_vocab_size = getattr(args, "vocab_size_in_config_file", None)
        args.padded_vocab_size = calculate_padded_vocab_size(
            ori_vocab_size, args.make_vocab_size_divisible_by, args.tensor_model_parallel_size
        )

    return tokenizer
