"""Compatibility alias for :mod:xtuner.v1.module.concept.olmo.decoder_layer."""

import sys

from xtuner.v1.module.concept.olmo import decoder_layer as _implementation
from xtuner.v1.module.concept.olmo.decoder_layer import ConceptOlmoDecoderLayer as ConceptOlmoDecoderLayer
from xtuner.v1.module.concept.olmo.decoder_layer import ConceptOlmoMLP as ConceptOlmoMLP


# Keep both paths identical, including private helpers and monkeypatch targets.
sys.modules[__name__] = _implementation
