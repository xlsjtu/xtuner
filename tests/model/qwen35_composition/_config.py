"""Reuse the public source recipe while disabling CPU compiler work."""

from dataclasses import replace
from types import SimpleNamespace

from examples.v1.qwen35_48l.model_configs import model_config


def build_config(tmp_path, variant):
    model = model_config({"r1": "gr", "n1": "ncp", "x1": "meta"}[variant])
    model.gr_config = replace(model.gr_config, compile_route=False, allow_eager_fallback=True)
    return SimpleNamespace(model_cfg=model)
