"""Load only the pinned InternTrain data modules, keeping this checkout's model code."""

import hashlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType


LOCK = Path(__file__).with_name("interntrain.lock.json")
PACKAGE = "_ncp_d48_interntrain"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def activate():
    lock = json.loads(LOCK.read_text())
    runtime = Path(os.environ.get("INTERNTRAIN_RUNTIME", lock["runtime_root"])).resolve(strict=True)
    native = Path(os.environ.get("INTERNTRAIN_NATIVE", lock["native_root"])).resolve(strict=True)
    if sha256(native / "SOURCE.json") != lock["native_receipt_sha256"]:
        raise ValueError("InternTrain native SOURCE.json differs from the pinned reference")
    native_files = json.loads((native / "SOURCE.json").read_text())["files"]
    for root, files in ((runtime, lock["runtime_files"]), (native / "internlm", native_files)):
        for name, expected in files.items():
            if sha256(root / name) != expected:
                raise ValueError(f"Pinned InternTrain dependency changed: {root / name}")
    if {str(p.relative_to(native / "internlm")) for p in (native / "internlm").rglob("*.py")} != set(native_files):
        raise ValueError("Unexpected Python files in the InternTrain native snapshot")
    loaded = sys.modules.get("internlm")
    if loaded and not Path(loaded.__file__).resolve().is_relative_to(native):
        raise ValueError("A different InternLM package is already imported")
    sys.path.insert(0, str(native))
    # A data-only namespace: never prepend the reference's whole xtuner checkout.
    module = ModuleType(PACKAGE)
    module.__path__ = [str(runtime)]
    sys.modules[PACKAGE] = module
    return sha256(LOCK)
