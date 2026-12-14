"""Executable HF text generation and bounded row-export contracts on CPU."""

import copy
import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from transformers import (
    Qwen3_5ForCausalLM,
    Qwen3_5MoeForCausalLM,
    Qwen3_5MoeTextConfig,
    Qwen3_5TextConfig,
)
from xtuner.v1.module.longcat_ngram import LongCatNgramConfig, LongCatNgramEmbedding
from xtuner.v1.module.longcat_ngram.checkpoint import iter_table_chunks, load_table_chunks, write_ngram_metadata
from xtuner.v1.module.longcat_ngram.hf_inference import LongCatHFModel


def models(moe=False, hybrid=False):
    kwargs = dict(
        vocab_size=17,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        layer_types=["linear_attention" if hybrid else "full_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        eos_token_id=2,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 1.0,
            "mrope_section": [1, 1, 2],
        },
    )
    if moe:
        config = Qwen3_5MoeTextConfig(
            **kwargs,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
        )
        backbone = Qwen3_5MoeForCausalLM(config).eval()
    else:
        config = Qwen3_5TextConfig(**kwargs)
        backbone = Qwen3_5ForCausalLM(config).eval()
    backbone.set_attn_implementation("eager")
    module = LongCatNgramEmbedding(LongCatNgramConfig(table_parameter_budget=1000), 17, 32, 2).eval()
    module.initialize()
    return backbone, module


class TestHFLongCatInference:
    @pytest.mark.parametrize("moe,hybrid", [(False, False), (True, False), (False, True), (True, True)])
    def test_prefetch_decode_reorder_and_generation(self, moe, hybrid, monkeypatch):
        if hybrid:
            from transformers.models.qwen3_5 import modeling_qwen3_5
            from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe

            # Select the official PyTorch GDN implementation on this CPU test;
            # no attention/state math is mocked or supplied by the port.
            for implementation in (modeling_qwen3_5, modeling_qwen3_5_moe):
                for kernel in (
                    "FusedRMSNormGated",
                    "causal_conv1d_fn",
                    "causal_conv1d_update",
                    "chunk_gated_delta_rule",
                    "fused_recurrent_gated_delta_rule",
                ):
                    monkeypatch.setattr(implementation, kernel, None)
        backbone, module = models(moe, hybrid)
        direct = LongCatHFModel(copy.deepcopy(backbone), copy.deepcopy(module), cpu_prefetch=False)
        prefetched = LongCatHFModel(backbone, module, cpu_prefetch=True)
        tokens = torch.tensor([[1, 5, 2, 4, 8], [6, 7, 9, 0, 3]])
        try:
            expected = direct(tokens, use_cache=False).logits
            torch.testing.assert_close(prefetched(tokens, use_cache=False).logits, expected, rtol=0, atol=0)
            prefix = prefetched(tokens[:, :3])
            cache = prefix.past_key_values
            cache.reorder_cache(torch.tensor([1, 0]))
            decoded = prefetched(tokens.flip(0)[:, 3:], past_key_values=cache).logits
            torch.testing.assert_close(decoded, expected.flip(0)[:, 3:], rtol=1e-5, atol=1e-6)
            generated = prefetched.generate(tokens[:1], max_new_tokens=2)
            assert 5 < generated.shape[1] <= 7
            assert not prefetched.session.histories
        finally:
            prefetched.close()

    def test_streamed_checkpoint_loader(self, tmp_path):
        backbone, module = models()
        backbone.save_pretrained(tmp_path)
        with safe_open(tmp_path / "model.safetensors", framework="pt") as file:
            index = dict.fromkeys(file.keys(), "model.safetensors")
        prefix = "model.longcat_ngram."
        chunks = dict(iter_table_chunks(module.table, prefix + "table.weight", max_bytes=64))
        chunks.update({prefix + key: value for key, value in module.state_dict().items() if key != "table.weight"})
        save_file(chunks, tmp_path / "ngram.safetensors")
        index.update(dict.fromkeys(chunks, "ngram.safetensors"))
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index, "metadata": {}}))
        write_ngram_metadata(module, tmp_path, prefix)
        # Prefer the shard index over the original single-file layout.
        (tmp_path / "model.safetensors").rename(tmp_path / "backbone.safetensors")
        index = {
            key: "backbone.safetensors" if value == "model.safetensors" else value for key, value in index.items()
        }
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index, "metadata": {}}))
        loaded = LongCatHFModel.from_pretrained(
            tmp_path, device="cpu", dtype=torch.float32, attn_implementation="eager"
        )
        try:
            # Export is deliberately BF16; reference must use the same exported rows.
            with torch.no_grad():
                module.table.weight.copy_(module.table.weight.bfloat16().float())
            reference = LongCatHFModel(backbone, module, cpu_prefetch=False)
            tokens = torch.tensor([[1, 6, 2, 4]])
            torch.testing.assert_close(loaded(tokens).logits, reference(tokens).logits, rtol=0, atol=0)
            assert loaded.ngram.table.weight.device.type == "cpu"
        finally:
            loaded.close()

    def test_chunk_loader_rejects_holes_and_wrong_shapes(self):
        _, module = models()
        chunks = dict(iter_table_chunks(module.table, "table", max_bytes=64))
        incomplete = dict(chunks)
        incomplete.pop(next(iter(incomplete)))
        with pytest.raises(ValueError, match="gaps"):
            load_table_chunks(module.table, "table", incomplete, incomplete.__getitem__)
        broken = {**chunks, next(iter(chunks)): torch.zeros(1, 1)}
        with pytest.raises(ValueError, match="shape"):
            load_table_chunks(module.table, "table", broken, broken.__getitem__)
