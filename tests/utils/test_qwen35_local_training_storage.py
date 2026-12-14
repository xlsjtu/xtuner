"""Local stage training accepts mounted output storage while scheduler runs retain their storage contract."""

import ast
from pathlib import Path

import pytest


class TestLocalTrainingStorage:
    @staticmethod
    def _validate(path: str, backend: str, world_size: int = 8) -> None:
        config = Path(__file__).resolve().parents[2] / "examples/v1/config/ncp_qwen35_v3_muon_self475k_s1s2.py"
        tree = ast.parse(config.read_text())
        function = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_validate_training_output"
        )
        namespace = {"Path": Path}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(config), "exec"), namespace)
        namespace["_validate_training_output"](Path(path), backend, world_size)

    def test_local_backend_accepts_existing_mount(self) -> None:
        self._validate("/mnt/shared-storage-user/llmrazor-share/heqiushi/stage1-test", "local")

    @pytest.mark.parametrize("path", ["relative/output", "/", "/tmp/run/../other"])
    def test_local_backend_rejects_invalid_output(self, path: str) -> None:
        with pytest.raises(ValueError, match="absolute non-root"):
            self._validate(path, "local")

    def test_local_backend_requires_single_eight_gpu_node(self) -> None:
        with pytest.raises(ValueError, match="eight GPUs"):
            self._validate("/tmp/stage1-test", "local", 16)

    def test_scheduler_backend_still_requires_formal_storage(self) -> None:
        with pytest.raises(ValueError, match="linzhouhan/kyyang"):
            self._validate("/mnt/shared-storage-user/llmrazor-share/heqiushi/stage1-test", "rjob")
        self._validate("/mnt/shared-storage-user/linzhouhan/kyyang/stage1-test", "rjob", 64)
