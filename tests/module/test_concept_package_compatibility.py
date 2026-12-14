"""Legacy import paths remain aliases of the organized component packages."""

import importlib
import pickle

import pytest


MODULE_PATHS = [
    ("concept_sequence", "concept.sequence", "ConceptChunkMerger"),
    ("concept_quantizer", "concept.quantizer", "ConceptQuantizer"),
    ("concept_olmo", "concept.olmo.stages", "EncoderStage"),
    ("attention.concept_olmo", "concept.olmo.attention", "ConceptOlmoAttention"),
    ("decoder_layer.concept_olmo_decoder_layer", "concept.olmo.decoder_layer", "ConceptOlmoDecoderLayer"),
    ("attention.concept_qwen35", "concept.qwen35.attention", "NCPQwen35V2MLA"),
    ("rms_norm.concept_qwen35", "concept.qwen35.norm", "ZeroCenteredRMSNorm"),
    ("mudd", "residual.mudd", "Qwen35MUDD"),
]


@pytest.mark.parametrize("legacy,canonical,class_name", MODULE_PATHS)
def test_legacy_module_identity_and_pickle(legacy, canonical, class_name, monkeypatch):
    old_name = f"xtuner.v1.module.{legacy}"
    new_name = f"xtuner.v1.module.{canonical}"
    old = importlib.import_module(old_name)
    new = importlib.import_module(new_name)
    assert old is new
    cls = getattr(new, class_name)
    assert getattr(old, class_name) is cls
    # Existing tools patch private globals through the old module path.
    marker = object()
    monkeypatch.setattr(old, "_compatibility_probe", marker, raising=False)
    assert new._compatibility_probe is marker
    # Old pickles resolve classes by their historical module path.
    with monkeypatch.context() as patch:
        patch.setattr(cls, "__module__", old_name)
        old_pickle = pickle.dumps(cls)
    assert pickle.loads(old_pickle) is cls


def test_quantizer_state_layout_and_cross_path_loading():
    import torch

    from xtuner.v1.module.concept.quantizer import ConceptQuantizer
    from xtuner.v1.module.concept_quantizer import ConceptQuantizer as LegacyQuantizer

    model = ConceptQuantizer(8, num_codebooks=2, codebook_size=4)
    state = model.state_dict()
    assert set(state) == {"codebook.0", "codebook.1"}
    restored = LegacyQuantizer(8, num_codebooks=2, codebook_size=4)
    restored.load_state_dict(state, strict=True)
    x = torch.randn(4, 1, 8)
    expected = model(x)
    actual = restored(x)
    torch.testing.assert_close(actual.vectors, expected.vectors)
    torch.testing.assert_close(actual.loss, expected.loss)
