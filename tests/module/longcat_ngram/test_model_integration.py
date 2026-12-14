"""Real XTuner model construction, packed/SP input and MTP embedding
contracts."""

import pytest
import torch

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.dense.conceptlm_qwen35_2b import ConceptLMQwen35Config
from xtuner.v1.model.dense.qwen3_5_text import Qwen3_5_VLTextDense2BConfig, Qwen3_5_VLTextDense4BConfig
from xtuner.v1.model.moe.ncp_moe import ConceptLMQwen35MoEConfig
from xtuner.v1.model.moe.qwen3_5_text import Qwen3_5_VLTextMoE35BA3BConfig
from xtuner.v1.model.moe.qwen3_5_text_split import Qwen3_5_VLTextMoE35BA3BSplitConfig
from xtuner.v1.module.longcat_ngram import LongCatNgramConfig
from xtuner.v1.module.mtp import MTPBlock


CONFIGS = (
    Qwen3_5_VLTextDense2BConfig,
    Qwen3_5_VLTextDense4BConfig,
    Qwen3_5_VLTextMoE35BA3BConfig,
    Qwen3_5_VLTextMoE35BA3BSplitConfig,
)


class TestNativeInputIntegration:
    @pytest.mark.parametrize("config_type", (ConceptLMQwen35Config, ConceptLMQwen35MoEConfig))
    def test_conceptlm_rejects_unimplemented_input_fusion(self, config_type: type) -> None:
        config = config_type(longcat_ngram=LongCatNgramConfig(table_parameter_budget=1000))
        with pytest.raises(ValueError, match="main-input n-gram contract"):
            config.build()

    @pytest.mark.parametrize("config_type", CONFIGS)
    def test_packing_local_shards_base_mtp_and_disabled(self, config_type):
        config = config_type(
            vocab_size=17,
            hidden_size=24,
            num_hidden_layers=0,
            eos_token_id=2,
            compile_cfg=False,
            longcat_ngram=LongCatNgramConfig(table_parameter_budget=1000, init_std=0.2),
        )
        model = config.build()
        model.init_weights()
        documents = (torch.tensor([[1, 3, 5]]), torch.tensor([[4, 2, 6, 8]]))
        seq = SequenceContext.from_input_ids(documents, device="cpu")
        expected = torch.cat(
            [
                model.longcat_ngram(model.embed_tokens(tokens), model.longcat_ngram.hash(tokens))
                for tokens in documents
            ],
            dim=1,
        )
        actual = model.embed_main_input(seq)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert model.longcat_ngram.projections[0].weight.std() > 0.1
        if config.tie_word_embeddings:
            assert model.lm_head.weight is model.embed_tokens.weight
        assert "longcat_ngram.table.weight" in model.load_spec_mapping
        # Model the local input view produced by SP; global tokens and cu_seq_lens
        # must determine history even when the shard starts inside a document.
        shard = SequenceContext(
            input_ids=seq.input_ids[:, 2:6],
            raw_input_ids=seq.input_ids,
            cu_seq_lens_q=seq.cu_seq_lens_q,
            cu_seq_lens_k=seq.cu_seq_lens_k,
            max_length_q=4,
            max_length_k=4,
            shard_start=2,
            position_ids=seq.position_ids[:, 2:6],
            device="cpu",
        )
        torch.testing.assert_close(model.embed_main_input(shard), expected[:, 2:6], rtol=0, atol=0)
        # Compose supplies base embeddings for MTP and retains token IDs for LongCat.
        seq.inputs_embeds = model.embed_tokens(seq.input_ids)
        base = seq.inputs_embeds.clone()
        torch.testing.assert_close(model.embed_main_input(seq), expected, rtol=0, atol=0)
        torch.testing.assert_close(MTPBlock._embed_future(seq, model.embed_tokens), base, rtol=0, atol=0)
        actual.sum().backward()
        assert model.longcat_ngram.table.weight.grad.abs().sum() > 0
        assert model.embed_tokens.weight.grad.abs().sum() > 0
        disabled = config.model_copy(update={"longcat_ngram": None}).build()
        assert disabled.longcat_ngram is None
        assert not any("longcat_ngram" in name for name in disabled.state_dict())
        seq.inputs_embeds = None
        torch.testing.assert_close(
            disabled.embed_main_input(seq), disabled.embed_tokens(seq.input_ids), rtol=0, atol=0
        )

    def test_native_hf_save_load_and_corruption_checks(self, tmp_path, monkeypatch):
        from contextlib import nullcontext

        import xtuner.v1.model.base as base_module
        from xtuner.v1.module.longcat_ngram.hf_inference import LongCatHFModel

        # Public I/O is accelerator-oriented; replace telemetry/synchronization
        # only so its actual LoadSpec, safetensors and metadata paths run on CPU.
        monkeypatch.setattr(base_module, "profile_time_and_memory", lambda _: nullcontext())
        monkeypatch.setattr(torch.cpu, "empty_cache", lambda: None, raising=False)
        monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
        config = Qwen3_5_VLTextDense2BConfig(
            vocab_size=17,
            hidden_size=24,
            num_hidden_layers=0,
            eos_token_id=2,
            compile_cfg=False,
            longcat_ngram=LongCatNgramConfig(table_parameter_budget=1000),
        )
        model = config.build()
        model.init_weights()
        with pytest.raises(NotImplementedError, match="bfloat16"):
            model.save_hf(tmp_path / "fp8", save_dtype=torch.float8_e4m3fn)
        model.save_hf(tmp_path)
        with torch.device("meta"):
            restored = config.build()
        # Public from_hf materializes the target after metadata validation. The
        # fingerprint comparison must use architecture, never copy a meta buffer.
        monkeypatch.setattr(base_module, "DEVICE", "cpu")
        restored.from_hf(tmp_path)
        for name, value in model.state_dict().items():
            expected = value.bfloat16().to(value.dtype) if value.is_floating_point() else value
            torch.testing.assert_close(restored.state_dict()[name], expected, rtol=0, atol=0)
        inference = LongCatHFModel.from_pretrained(tmp_path, device="cpu", dtype=torch.float32)
        inference.close()
        # Strict=False may ignore VLM extras, but must never ignore missing table
        # metadata/projections and silently train a randomly initialized module.
        import json

        path = tmp_path / "model.safetensors.index.json"
        index = json.loads(path.read_text())
        del index["weight_map"][next(k for k in index["weight_map"] if "projections.0.weight" in k)]
        path.write_text(json.dumps(index))
        with pytest.raises(ValueError, match="Incomplete LongCat"):
            restored.from_hf(tmp_path, strict=False)


def test_disabled_save_helpers_accept_lightweight_legacy_models(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    import xtuner.v1.model.base as base_module

    model = object.__new__(base_module.BaseModel)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(hf_save_cfg=SimpleNamespace(bucket_size=1024))
    model._init_load_spec = lambda: None
    model._assert_load_spec_initialized = lambda: None
    calls = []
    model._save_hf = lambda **kwargs: calls.append(kwargs)
    monkeypatch.setattr(base_module, "profile_time_and_memory", lambda _: nullcontext())
    model.save_hf(tmp_path)
    assert len(calls) == 1
    assert list(model._get_hf_param([], dtype=torch.float32)) == []


@pytest.mark.parametrize("moe", (False, True))
def test_visual_deepstack_rejected_before_decoder_work(moe):
    from xtuner.v1.model.dense.qwen3vl_text import Qwen3VLTextDense
    from xtuner.v1.model.moe.qwen3vl_text import Qwen3VLTextMoE

    cls = Qwen3VLTextMoE if moe else Qwen3VLTextDense
    model = object.__new__(cls)
    torch.nn.Module.__init__(model)
    model.longcat_ngram = torch.nn.Identity()
    seq = SequenceContext.from_input_ids((torch.tensor([[1, 3, 5]]),), device="cpu")
    seq.deepstack_visual_embeds = [torch.ones(1, 4)]
    with pytest.raises(ValueError, match="text inputs only"):
        if moe:
            model._forward(seq, None)
        else:
            model(seq)
