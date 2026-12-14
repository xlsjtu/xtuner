"""Standalone recipe preparation and actual native loader continuation."""

import copy
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest


def preparation_tool(name):
    path = Path(__file__).resolve().parents[3] / "tools/interntrain" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("source_count", [1, 2])
def test_prepared_plain_sources_native_restore(tmp_path, source_count):
    if not os.environ.get("H_IT_NATIVE") or not os.environ.get("H_IT_INITIAL"):
        pytest.skip("requires prepared native source and local Qwen3.5 tokenizer")
    import torch
    import torch.distributed as dist

    from transformers import AutoTokenizer
    from xtuner.v1.datasets.interntrain.h_native import HNativeDataloaderConfig

    raw = tmp_path / "original.jsonl"
    original = json.dumps(dict(text="alpha beta gamma delta " * 1500, untouched="preserve")) + "\n"
    raw.write_text(original)
    recipe = tmp_path / "recipe.json"
    recipe.write_text(
        json.dumps(
            dict(
                sources=[
                    dict(name=f"source{i}", weight=i + 1, files=[raw.name], text_field="text")
                    for i in range(source_count)
                ]
            )
        )
    )
    tool = preparation_tool("prepare_plan")
    plan_path = tool.prepare(recipe, os.environ["H_IT_INITIAL"], os.environ["H_IT_NATIVE"], 64, tmp_path / "prepared")
    assert raw.read_text() == original
    receipt = json.loads((plan_path.parent / "PREPARE_COMPLETE.json").read_text())
    assert receipt["passed"] and receipt["stage"] == "raw_preparation"
    assert receipt["actual_data_admission_passed"] is False
    assert receipt["production_training_admitted"] is False
    plan = json.loads(plan_path.read_text())
    assert len(plan["sources"]) == source_count
    assert json.loads(Path(plan["sources"][0]["files"][0]["path"]).read_text())["untouched"] == "preserve"
    with pytest.raises(FileExistsError):
        tool.prepare(recipe, os.environ["H_IT_INITIAL"], os.environ["H_IT_NATIVE"], 64, tmp_path / "prepared")
    tokenizer = AutoTokenizer.from_pretrained(os.environ["H_IT_INITIAL"], local_files_only=True)
    config = HNativeDataloaderConfig(
        source_root=os.environ["H_IT_NATIVE"], config_path=str(plan_path), context_length=64
    )
    mesh = SimpleNamespace(size=lambda: 1, get_local_rank=lambda: 0)
    dist.init_process_group("gloo", init_method="file://" + str(tmp_path / "gloo"), rank=0, world_size=1)
    loaders = []
    try:
        first = config.build(tokenizer, mesh, global_batch_size=1, micro_batch_size=1, seed=42)
        loaders.append(first)
        next(iter(first))
        state = copy.deepcopy(first.get_state_dict())
        expected = next(iter(first))
        restored = config.build(tokenizer, mesh, global_batch_size=1, micro_batch_size=1, seed=42)
        loaders.append(restored)
        restored.load_state_dict(state)
        actual = next(iter(restored))
        assert torch.equal(expected[0]["seq_ctx"].input_ids, actual[0]["seq_ctx"].input_ids)
        assert torch.equal(expected[0]["shifted_labels"], actual[0]["shifted_labels"])
        for field in ("cu_seq_lens_q", "position_ids"):
            assert torch.equal(getattr(expected[0]["seq_ctx"], field), getattr(actual[0]["seq_ctx"], field))
    finally:
        for loader in loaders:
            loader.close()
        dist.destroy_process_group()
