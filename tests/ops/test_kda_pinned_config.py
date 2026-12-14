"""Selection-only regressions without importing CUDA or model dependencies."""

import ast
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest


def _selector() -> Any:
    path = Path(__file__).resolve().parents[2] / "xtuner/v1/__init__.py"
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_select_pinned_configs")
    scope: dict[str, Any] = {"Any": Any}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    return scope[node.name]


def _config(warps: int, block: int = 32, hook: Any = None) -> Any:
    return SimpleNamespace(
        all_kwargs=lambda: {"BK": block, "BV": 64, "num_warps": warps, "num_stages": 2}, pre_hook=hook
    )


class TestKDAPinnedConfig:
    @pytest.mark.parametrize("wrapped", [False, True])
    def test_only_warp_changes(self, wrapped: bool) -> None:
        kernel = SimpleNamespace(__module__="fla.ops.kda.chunk_bwd", __name__="chunk_kda_bwd_kernel_wy_dqkg_fused")
        if wrapped:
            kernel = SimpleNamespace(fn=kernel)
        configs = [_config(2), _config(4, block=64), _config(4, hook=object()), _config(4)]
        select = _selector()
        assert select(kernel, configs, 4)[0] is configs[3]
        assert select(kernel, configs, 2)[0] is configs[0]
        assert select(kernel, configs, None)[0] is configs[0]
        assert len(configs) == 4
        with pytest.raises(ValueError, match="no matching pinned config"):
            select(kernel, configs[:3], 4)

    def test_conv_bd_selects_only_matching_config(self) -> None:
        kernel = SimpleNamespace(__module__="fla.modules.conv.triton.kernels", __name__="causal_conv1d_bwd_kernel")
        configs = [
            SimpleNamespace(all_kwargs=lambda bd=bd, w=w: {"BD": bd, "num_warps": w, "num_stages": 3}, pre_hook=None)
            for bd, w in [(16, 4), (32, 8), (32, 4)]
        ]
        select = _selector()
        assert select(kernel, configs, 4)[0] is configs[0]
        assert select(SimpleNamespace(fn=kernel), configs, 4, 32)[0] is configs[2]
        with pytest.raises(ValueError, match="XTUNER_FLA_CONV_BWD_BD"):
            select(kernel, configs[:2], None, 32)
        kernel.__module__ = "other"
        assert select(kernel, configs, None, 32)[0] is configs[0]

    def test_unrelated_kernel_and_empty_configs(self) -> None:
        select = _selector()
        configs = [_config(2), _config(4)]
        kernel = SimpleNamespace(__module__="other", __name__="chunk_kda_bwd_kernel_wy_dqkg_fused")
        assert select(kernel, configs, 4)[0] is configs[0]
        assert select(kernel, [], 4) == []


class TestKDAWarpPolicy:
    @pytest.mark.parametrize("value,policy", [("3", "pinned"), ("4", "auto")])
    def test_rejects_invalid_combination(self, monkeypatch: pytest.MonkeyPatch, value: str, policy: str) -> None:
        path = Path(__file__).resolve().parents[2] / "xtuner/v1/__init__.py"
        tree = ast.parse(path.read_text())
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_configure_triton_autotune")
        scope: dict[str, Any] = {"os": os}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
        monkeypatch.setenv("XTUNER_DETERMINISTIC", "false")
        monkeypatch.setenv("XTUNER_TRITON_CONFIG_POLICY", policy)
        monkeypatch.setenv("XTUNER_KDA_WY_NUM_WARPS", value)
        with pytest.raises(ValueError, match="XTUNER_KDA_WY_NUM_WARPS"):
            scope[node.name]()
