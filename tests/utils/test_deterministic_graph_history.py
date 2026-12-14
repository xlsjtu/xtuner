import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path


class TestDeterministicGraphHistory:
    def test_shape_history_keeps_static_graph_selection(self) -> None:
        """Keep warm and cold processes on the same reduction graph."""
        misc = Path(__file__).resolve().parents[2] / "xtuner/v1/utils/misc.py"
        script = textwrap.dedent("""
            import ast
            import hashlib
            import json
            import os
            import sys
            from pathlib import Path
            from typing import Any
            import torch
            from torch._inductor.fx_passes.pad_mm import should_pad_common
            from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
            torch._dynamo.config.automatic_dynamic_shapes = True
            torch._dynamo.config.assume_static_by_default = True
            mode = FakeTensorMode()
            def fake_cuda(shape: tuple[int, int]) -> torch.Tensor:
                return FakeTensor(mode, torch.empty(shape, device="meta", dtype=torch.bfloat16),
                                  torch.device("cuda:0"))
            mat1, mat2 = fake_cuda((12, 8192)), fake_cuda((8192, 12))
            torch._inductor.config.shape_padding = True
            assert should_pad_common(mat1, mat2)
            path = Path(sys.argv[1])
            module = ast.parse(path.read_text(), filename=str(path))
            wanted = {"set_deterministic", "_pin_inductor_reduction_configs"}
            functions = [node for node in module.body if isinstance(node, ast.FunctionDef)
                         and node.name in wanted]
            extracted = ast.fix_missing_locations(ast.Module(body=functions, type_ignores=[]))
            namespace = {"os": os, "torch": torch}
            exec(compile(extracted, str(path), "exec"), namespace)
            namespace["set_deterministic"]()
            graphs, executions, outputs = [], [], []

            def backend(graph: Any, inputs: list[Any]) -> Any:
                graph_id = len(graphs)
                symbolic = any(isinstance(value, torch.SymInt) or
                    isinstance(value, torch.Tensor) and
                    any(isinstance(dim, torch.SymInt) for dim in value.shape)
                    for value in inputs)
                graphs.append({"symbolic": symbolic,
                               "codehash": hashlib.sha256(graph.code.encode()).hexdigest()})

                def execute(*args: Any) -> Any:
                    executions.append(graph_id)
                    return graph.forward(*args)

                return execute

            def reduction(value: torch.Tensor) -> torch.Tensor:
                return value.sum(dim=0)

            compiled = torch.compile(reduction, backend=backend, fullgraph=True)
            for size in json.loads(sys.argv[2]):
                value = torch.arange(size * 4, dtype=torch.float32, device="cpu").reshape(size, 4)
                outputs.append(compiled(value).tolist())
            print(json.dumps({"graphs": graphs, "executions": executions, "outputs": outputs,
                              "automatic_dynamic_shapes": torch._dynamo.config.automatic_dynamic_shapes,
                              "shape_padding_eligible": should_pad_common(mat1, mat2)}))
        """)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
        results = []
        for sizes in ([16, 8, 16], [16]):
            output = subprocess.check_output(
                [sys.executable, "-c", script, str(misc), json.dumps(sizes)],
                env=env, text=True, timeout=180,
            )
            results.append(json.loads(output))
        warm, cold = results
        assert not warm["automatic_dynamic_shapes"] and not cold["automatic_dynamic_shapes"]
        assert not warm["shape_padding_eligible"] and not cold["shape_padding_eligible"]
        assert warm["executions"][0] == warm["executions"][-1]
        assert all(not graph["symbolic"] for result in results for graph in result["graphs"])
        warm_graph = warm["graphs"][warm["executions"][-1]]
        cold_graph = cold["graphs"][cold["executions"][-1]]
        assert warm_graph["codehash"] == cold_graph["codehash"]
        assert warm["outputs"][0] == warm["outputs"][-1] == cold["outputs"][-1]
