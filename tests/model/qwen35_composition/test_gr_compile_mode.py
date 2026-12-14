"""Configuration plumbing only; no compiler execution or numerical claims."""

import json
from dataclasses import replace
from typing import Any, Callable

import pytest

from examples.v1.qwen35_48l.model_configs import model_config
from xtuner.v1.module.residual import gated_residual as gr


class TestGRCompileMode:
    def test_default_and_validation(self) -> None:
        assert gr.GRConfig().compile_mode == "default"
        with pytest.raises(ValueError, match="Unsupported GR compile_mode"):
            gr.GRConfig(compile_mode="max-autotune")

    def test_compile_options_and_cache_separation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls = []

        def compile_stub(fn: Callable, **kwargs: Any) -> Callable:
            calls.append(kwargs)
            return fn

        monkeypatch.setattr(gr, "_GR_COMPILED_CACHE", {})
        monkeypatch.setattr(gr, "_configure_dynamo_cache", lambda: None)
        monkeypatch.setattr(gr.torch, "compile", compile_stub)
        default = gr._get_functions(16, 4, 1e-6, True)
        assert len(calls) == 7
        assert all(options == {"fullgraph": True, "dynamic": False} for options in calls)
        assert gr._get_functions(16, 4, 1e-6, True, "default") is default
        assert len(calls) == 7
        tuned = gr._get_functions(16, 4, 1e-6, True, "max-autotune-no-cudagraphs")
        assert tuned is not default
        assert len(calls) == 14
        assert all(
            options == {"fullgraph": True, "dynamic": False, "mode": "max-autotune-no-cudagraphs"}
            for options in calls[7:]
        )
        assert gr._get_functions(16, 4, 1e-6, True, "max-autotune-no-cudagraphs") is tuned
        gr._get_functions(16, 4, 1e-6, False, "max-autotune-no-cudagraphs")
        assert len(calls) == 14

    @pytest.mark.parametrize("variant", ["gr", "ncp", "meta"])
    def test_model_config_serializes_mode(self, variant: str) -> None:
        config = model_config(variant)
        config.gr_config = replace(config.gr_config, compile_mode="max-autotune-no-cudagraphs")
        config.validate_gr()
        assert json.loads(config.model_dump_json())["gr_config"]["compile_mode"] == "max-autotune-no-cudagraphs"
        assert config.gr_config.allow_eager_fallback is False
        restored = type(config).model_validate_json(config.model_dump_json())
        assert restored.gr_config == config.gr_config

    def test_controller_receives_mode_and_preserves_state_keys(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(gr, "_GR_COMPILED_CACHE", {})
        monkeypatch.setattr(gr, "_configure_dynamo_cache", lambda: None)
        monkeypatch.setattr(gr.torch, "compile", lambda fn, **kwargs: fn)
        default = gr.GatedResidualBlock(16, gr.GRConfig(compile_route=True))
        tuned = gr.GatedResidualBlock(
            16, gr.GRConfig(compile_route=True, compile_mode="max-autotune-no-cudagraphs", allow_eager_fallback=False)
        )
        assert tuned.compile_mode == "max-autotune-no-cudagraphs"
        assert tuned._functions() is gr._get_functions(16, 4, 1e-6, True, tuned.compile_mode)
        assert set(default.state_dict()) == set(tuned.state_dict())
        assert tuned.allow_eager_fallback is False

    def test_compile_initialization_error_does_not_fallback(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fail(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("compiler error fixture")

        monkeypatch.setattr(gr, "_get_functions", fail)
        with pytest.raises(RuntimeError, match="compiler error fixture"):
            gr.GatedResidualBlock(
                16,
                gr.GRConfig(compile_route=True, compile_mode="max-autotune-no-cudagraphs", allow_eager_fallback=False),
            )
