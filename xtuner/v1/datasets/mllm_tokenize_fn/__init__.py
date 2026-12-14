from .base_mllm_tokenize_fn import OSSLoaderConfig
from .glm53_vl_tokenize_fn import Glm53VLTokenizeFnConfig, Glm53VLTokenizeFunction


def __getattr__(name: str):
    if name in {"InternS1VLTokenizeFnConfig", "InternS1VLTokenizeFunction"}:
        from . import intern_s1_vl_tokenize_fn as intern_s1_module

        return getattr(intern_s1_module, name)
    if name in {"Qwen3VLTokenizeFnConfig", "Qwen3VLTokenizeFunction"}:
        from . import qwen3_vl_tokenize_fn as qwen3_module

        return getattr(qwen3_module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "InternS1VLTokenizeFunction",
    "InternS1VLTokenizeFnConfig",
    "Qwen3VLTokenizeFnConfig",
    "Qwen3VLTokenizeFunction",
    "OSSLoaderConfig",
    "Glm53VLTokenizeFnConfig",
    "Glm53VLTokenizeFunction",
]
