import inspect
import os
from typing import Any, cast

import faulthandler as _faulthandler

_fh_sec = os.environ.get("NCP_FAULTHANDLER_SEC")
if _fh_sec:
    _faulthandler.dump_traceback_later(int(_fh_sec), repeat=True)


_GDN_FWD_H_KERNELS = (
    "chunk_gated_delta_rule_fwd_kernel_h",
    "chunk_gated_delta_rule_fwd_kernel_h_blockdim64",
)
_GDN_FWD_H_BLOCKLIST_ENV = "XTUNER_GDN_FWD_H_BLOCKLIST"
_GDN_FWD_H_PIN_ENV = "XTUNER_GDN_FWD_H_PIN"
# H200 (Triton 3.5.1, FLA 0.5.1) microbenchmark + production nsys traces,
# 2026-12-13: for these kernels the BV=64, num_warps=2, num_stages>=3 corner
# runs 4.9-6.5x slower than the best candidate. Production autotunes with
# FLA_CACHE_MODE=disabled (fresh benchmark every run), so a contended startup
# can pick the corner and keep it for the whole run (observed as the 6.12ms
# launch pattern in the 8-GPU Stage1 trace).
_GDN_FWD_H_BLOCKLIST_DEFAULT = "64,2,3;64,2,4"


def _parse_config_ids(raw: str, option: str) -> tuple[tuple[int, int, int], ...]:
    try:
        return tuple(tuple(int(x) for x in item.split(",")) for item in raw.split(";") if item)
    except ValueError as e:
        raise ValueError(f"{option} must be 'BV,warps,stages' tuples joined by ';', got {raw!r}") from e


def _gdn_fwd_h_blacklist() -> tuple[tuple[int, int, int], ...]:
    raw = os.getenv(_GDN_FWD_H_BLOCKLIST_ENV)
    if raw is None:
        raw = _GDN_FWD_H_BLOCKLIST_DEFAULT
    if raw.lower() in ("", "off", "false", "0"):
        return ()
    return _parse_config_ids(raw, _GDN_FWD_H_BLOCKLIST_ENV)


def _is_gdn_fwd_h(fn: Any) -> bool:
    kernel = getattr(fn, "fn", fn)
    return (getattr(kernel, "__name__", None) or "") in _GDN_FWD_H_KERNELS


def _filter_gdn_fwd_h_configs(configs: list[Any]) -> list[Any]:
    blocked = _gdn_fwd_h_blacklist()
    if not blocked:
        return configs
    kept = [
        c
        for c in configs
        if (c.kwargs.get("BV"), c.num_warps, c.num_stages) not in blocked
    ]
    # Never leave the autotuner without candidates.
    return kept or configs


def _select_pinned_configs(
    fn: Any,
    configs: list[Any],
    kda_num_warps: int | None,
    conv_bd: int | None = None,
    gdn_fwd_h_pin: tuple[int, int, int] | None = None,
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
    elif gdn_fwd_h_pin is not None and target[1] in _GDN_FWD_H_KERNELS:
        # Deterministic pin of the measured-best candidate (not the list head).
        for config in configs:
            if (
                config.kwargs.get("BV") == gdn_fwd_h_pin[0]
                and config.num_warps == gdn_fwd_h_pin[1]
                and config.num_stages == gdn_fwd_h_pin[2]
            ):
                return [config]
        raise ValueError(f"{target[1]} has no candidate for {_GDN_FWD_H_PIN_ENV}={','.join(map(str, gdn_fwd_h_pin))}")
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
    elif target[1] in _GDN_FWD_H_KERNELS:
        # Deterministic head-of-list pin, minus measured pathological corners.
        return _filter_gdn_fwd_h_configs(configs)[:1]
    else:
        return configs[:1]
    expected = {**configs[0].all_kwargs(), **override}
    for config in configs:
        if config.all_kwargs() == expected and config.pre_hook is configs[0].pre_hook:
            return [config]
    raise ValueError(f"{target[1]} has no matching pinned config for {option}")


def _patch_triton_autotune_for_determinism(
    kda_num_warps: int | None = None,
    conv_bd: int | None = None,
    gdn_fwd_h_pin: tuple[int, int, int] | None = None,
) -> None:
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
            configs = _select_pinned_configs(fn, configs, kda_num_warps, conv_bd, gdn_fwd_h_pin)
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
            # candidates here so KDA/conv/GDN overrides can still select their match.
            return original_autotune(configs, *args, **kwargs)(fn)

        return decorate

    patched = cast(Any, deterministic_autotune)
    patched._xtuner_deterministic_patched = True
    patched._xtuner_original_autotune = original_autotune
    triton.autotune = patched


def _patch_triton_autotune_gdn_filter() -> None:
    """In auto policy, only filter pathological GDN fwd_h candidates.

    Everything else keeps full autotune freedom; the GDN fwd_h kernels lose
    only the measured pathological corners from their candidate list.
    """
    if not _gdn_fwd_h_blacklist():
        return
    from triton.runtime.autotuner import Autotuner

    original_init = Autotuner.__init__
    if getattr(original_init, "_xtuner_gdn_filter_patched", False):
        return

    def filtered_init(
        self: Any, fn: Any, arg_names: list[str], configs: list[Any], *args: Any, **kwargs: Any
    ) -> None:
        if _is_gdn_fwd_h(fn):
            configs = _filter_gdn_fwd_h_configs(configs)
        original_init(self, fn, arg_names, configs, *args, **kwargs)

    patched = cast(Any, filtered_init)
    patched._xtuner_gdn_filter_patched = True
    patched._xtuner_original_init = original_init
    Autotuner.__init__ = patched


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
    gdn_pin: tuple[int, int, int] | None = None
    gdn_pin_raw = os.getenv(_GDN_FWD_H_PIN_ENV)
    if gdn_pin_raw is not None:
        (gdn_pin,) = _parse_config_ids(gdn_pin_raw, _GDN_FWD_H_PIN_ENV)
        if policy != "pinned":
            raise ValueError(f"{_GDN_FWD_H_PIN_ENV} requires XTUNER_TRITON_CONFIG_POLICY=pinned")
    _gdn_fwd_h_blacklist()  # validate env format early
    if policy == "pinned":
        _patch_triton_autotune_for_determinism(
            int(kda_warps) if kda_warps is not None else None,
            int(conv_bd) if conv_bd is not None else None,
            gdn_pin,
        )
    else:
        _patch_triton_autotune_gdn_filter()


_configure_triton_autotune()

if os.environ.get("NCP_DISABLE_RECURSIVE_DICT_TAGS") == "1":
    # PyTorch 2.12 disables this C++ optimization by default after three
    # segfaults in recursive dict-tag guard evaluation (pytorch #181873).
    import torch._dynamo as _torch_dynamo

    if not hasattr(_torch_dynamo.config, "use_recursive_dict_tags_for_guards"):
        raise RuntimeError("PyTorch build lacks use_recursive_dict_tags_for_guards")
    _torch_dynamo.config.use_recursive_dict_tags_for_guards = False

from . import patch  # noqa: E402,F401
