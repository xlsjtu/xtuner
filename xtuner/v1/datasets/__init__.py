from .attention_balanced_sampler import AttentionBalancedSampler
from .build import build_dataloader, build_datasets
from .collator import fake_collator, intern_s1_vl_sft_collator, qwen3_vl_sft_collator, sft_llm_collator
from .config import (
    BaseTokenizeFnConfig,
    DataloaderConfig,
    DatasetCombine,
    DatasetConfig,
    DatasetConfigList,
    DatasetConfigListAdatper,
)
from .ftdp import FTDPTokenizeFnConfig, FtdpTokenizeFunction
from .jsonl import JsonlDataset
from .megatron_indexed import MegatronIndexedDataset, resolve_megatron_prefixes
from .ncp_packed import NCPPackedDataset, ncp_packed_collator
from .packing import ExpandSoftPackDataset, HardPackDataset, MLLMPretrainHybridPackDataset, _LegacySoftPackDataset
from .preset_pack import PresetPackDataset
from .preset_sampler import PresetSampler
from .pt_tokenize_fn import (
    LongTextPretrainTokenizeFunction,
    LongTextPretrainTokenizeFunctionConfig,
    PretrainTokenizeFunction,
    PretrainTokenizeFunctionConfig,
)
from .rl_tokenize_fn import RLTextTokenizeFnConfig
from .sampler import LengthGroupedSampler, ParallelSampler
from .sft_tokenize_fn import OpenaiTokenizeFunction, OpenaiTokenizeFunctionConfig
from .utils import CachableTokenizeFunction, calculate_file_sha256, calculate_xxhash, tokenizer_hash
from .vlm_jsonl import VLMJsonlDataset


def __getattr__(name: str):
    if name in {
        "InternS1VLTokenizeFnConfig",
        "InternS1VLTokenizeFunction",
        "Qwen3VLTokenizeFnConfig",
        "Qwen3VLTokenizeFunction",
    }:
        from . import mllm_tokenize_fn

        return getattr(mllm_tokenize_fn, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


from . import _hardcode_patch  # isort: skip
from .mllm_tokenize_fn import Glm53VLTokenizeFnConfig, Glm53VLTokenizeFunction


__all__ = [
    "PresetPackDataset",
    "PresetSampler",
    "JsonlDataset",
    "MegatronIndexedDataset",
    "NCPPackedDataset",
    "ncp_packed_collator",
    "resolve_megatron_prefixes",
    "CachableTokenizeFunction",
    "calculate_file_sha256",
    "calculate_xxhash",
    "tokenizer_hash",
    "_LegacySoftPackDataset",
    "ExpandSoftPackDataset",
    "HardPackDataset",
    "MLLMPretrainHybridPackDataset",
    "LongTextPretrainTokenizeFunction",
    "LongTextPretrainTokenizeFunctionConfig",
    "PretrainTokenizeFunctionConfig",
    "PretrainTokenizeFunction",
    "ParallelSampler",
    "AttentionBalancedSampler",
    "LengthGroupedSampler",
    "build_datasets",
    "build_dataloader",
    "sft_llm_collator",
    "fake_collator",
    "intern_s1_vl_sft_collator",
    "qwen3_vl_sft_collator",
    "FtdpTokenizeFunction",
    "InternS1VLTokenizeFunction",
    "Qwen3VLTokenizeFnConfig",
    "Qwen3VLTokenizeFunction",
    "VLMJsonlDataset",
    "FTDPTokenizeFnConfig",
    "InternS1VLTokenizeFnConfig",
    "RLTokenizeFnConfig",
    "DatasetConfigList",
    "DataloaderConfig",
    "BaseTokenizeFnConfig",
    "DatasetCombine",
    "DatasetConfigListAdatper",
    "DatasetConfig",
    "OpenaiTokenizeFunctionConfig",
    "OpenaiTokenizeFunction",
    "Glm53VLTokenizeFnConfig",
    "Glm53VLTokenizeFunction",
]
