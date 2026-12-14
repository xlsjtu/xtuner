"""Load isolated data helpers without initializing XTuner's model stack."""

import importlib.util
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "xtuner/v1/datasets/interntrain"
NATIVE_ROOT = Path(os.environ.get("XTUNER_INTERNTRAIN_SOURCE_ROOT", "/nonexistent/interntrain-d-assets"))


def load(name):
    spec = importlib.util.spec_from_file_location(name, PACKAGE / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module
