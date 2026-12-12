import inspect
import os
from typing import Any, cast

import faulthandler as _faulthandler

_fh_sec = os.environ.get("NCP_FAULTHANDLER_SEC")
if _fh_sec:
    _faulthandler.dump_traceback_later(int(_fh_sec), repeat=True)


def _select_pinned_configs(
    fn: Any, configs: list[Any], kda_num_warps: int | None, conv_bd: int | None = None
) -> list[Any]:
    kernel = getattr(fn, "fn", fn)
    target = (getattr(kernel, "__module__", None), getattr(kernel, "__name__", None))
    if not configs:
        return []
    if kda_num_warps is not None and target == ("fla.ops.kda.chunk_bwd", "chunk_kda_bwd_kernel_wy_dqkg_fused"):
        override = {"num_warps": kda_num_warps}
        option = "XTUNER_KDA_WY_NUM_WARPS"
    elif conv_bd is not None and target == ("fla.modules.conv.triton.kernels", "causal_conv1d_bwd_kernel"):
        override = {"BD": conv_bd}
        option = "XTUNER_FLA_CONV_BWD_BD"
    elif target == (
        "fla.ops.common.chunk_delta_h",
        "chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64",
    ):
        # FLA 0.4 orders the DHU candidates from the largest pipeline first.
        # On H200 its first config can exceed shared memory for FP32 inputs.
        # Pin the same small, deterministic candidate that FLA 0.5 lists first.
        for config in configs:
            if config.kwargs.get("BV") == 32 and config.num_warps == 2 and config.num_stages == 2:
                return [config]
        return configs[:1]
    else:
        return configs[:1]
    expected = {**configs[0].all_kwargs(), **override}
    for config in configs:
        if config.all_kwargs() == expected and config.pre_hook is configs[0].pre_hook:
            return [config]
    raise ValueError(f"{target[1]} has no matching pinned config for {option}")


def _patch_triton_autotune_for_determinism(kda_num_warps: int | None = None, conv_bd: int | None = None) -> None:
    """Pin kernel selection before importing FLA or other Triton operators."""
    import triton
    from triton.runtime.autotuner import Autotuner

    # FLA 0.5's CachedAutotuner constructs an Autotuner subclass directly,
    # bypassing triton.autotune. Pin the shared constructor as well, before
    # importing FLA: SP changes head counts and therefore its tuning keys.
    # FLA's on-disk config lookup can replace even a single pinned candidate.
    os.environ["FLA_CACHE_MODE"] = "disabled"

    original_init = Autotuner.__init__
    if not getattr(original_init, "_xtuner_deterministic_patched", False):
        supports_cache_results = "cache_results" in inspect.signature(original_init).parameters

        def deterministic_init(
            self: Any, fn: Any, arg_names: list[str], configs: list[Any], *args: Any, **kwargs: Any
        ) -> None:
            configs = _select_pinned_configs(fn, configs, kda_num_warps, conv_bd)
            if supports_cache_results:
                kwargs["cache_results"] = False
            else:
                kwargs.pop("cache_results", None)
            original_init(self, fn, arg_names, configs, *args, **kwargs)

        patched_init = cast(Any, deterministic_init)
        patched_init._xtuner_deterministic_patched = True
        patched_init._xtuner_original_init = original_init
        Autotuner.__init__ = patched_init

    original_autotune = triton.autotune
    if getattr(original_autotune, "_xtuner_deterministic_patched", False):
        return

    supports_autotune_cache = "cache_results" in inspect.signature(original_autotune).parameters

    def deterministic_autotune(configs: list[Any], *args: Any, **kwargs: Any) -> Any:
        if supports_autotune_cache:
            kwargs["cache_results"] = False
        else:
            kwargs.pop("cache_results", None)

        def decorate(fn: Any) -> Any:
            # The patched Autotuner.__init__ pins the candidate list; keep all
            # candidates here so KDA/conv overrides can still select their match.
            return original_autotune(configs, *args, **kwargs)(fn)

        return decorate

    patched = cast(Any, deterministic_autotune)
    patched._xtuner_deterministic_patched = True
    patched._xtuner_original_autotune = original_autotune
    triton.autotune = deterministic_autotune


def _configure_triton_autotune() -> None:
    deterministic = os.getenv("XTUNER_DETERMINISTIC") == "true"
    policy = os.getenv("XTUNER_TRITON_CONFIG_POLICY")
    if policy is None:
        policy = "pinned" if deterministic else "auto"
    if policy not in ("auto", "pinned"):
        raise ValueError("XTUNER_TRITON_CONFIG_POLICY must be 'auto' or 'pinned'")
    if deterministic and policy != "pinned":
        raise ValueError("XTUNER_TRITON_CONFIG_POLICY must be 'pinned' when XTUNER_DETERMINISTIC=true")
    kda_warps = os.getenv("XTUNER_KDA_WY_NUM_WARPS")
    if kda_warps is not None:
        if kda_warps not in ("2", "4"):
            raise ValueError("XTUNER_KDA_WY_NUM_WARPS must be '2' or '4'")
        if policy != "pinned":
            raise ValueError("XTUNER_KDA_WY_NUM_WARPS requires XTUNER_TRITON_CONFIG_POLICY=pinned")
    conv_bd = os.getenv("XTUNER_FLA_CONV_BWD_BD")
    if conv_bd is not None:
        if conv_bd not in ("16", "32"):
            raise ValueError("XTUNER_FLA_CONV_BWD_BD must be '16' or '32'")
        if policy != "pinned":
            raise ValueError("XTUNER_FLA_CONV_BWD_BD requires XTUNER_TRITON_CONFIG_POLICY=pinned")
    if policy == "pinned":
        _patch_triton_autotune_for_determinism(
            int(kda_warps) if kda_warps is not None else None, int(conv_bd) if conv_bd is not None else None
        )


_configure_triton_autotune()

if os.environ.get("NCP_DISABLE_RECURSIVE_DICT_TAGS") == "1":
    # PyTorch 2.12 disables this C++ optimization by default after three
    # segfaults in recursive dict-tag guard evaluation (pytorch #181873).
    import torch._dynamo as _torch_dynamo

    if not hasattr(_torch_dynamo.config, "use_recursive_dict_tags_for_guards"):
        raise RuntimeError("PyTorch build lacks use_recursive_dict_tags_for_guards")
    _torch_dynamo.config.use_recursive_dict_tags_for_guards = False

from . import patch  # noqa: E402,F401
