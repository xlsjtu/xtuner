"""Compatibility alias for :mod:xtuner.v1.module.concept.olmo.attention."""

import sys

from xtuner.v1.module.concept.olmo import attention as _implementation
from xtuner.v1.module.concept.olmo.attention import ConceptOlmoAttention as ConceptOlmoAttention
from xtuner.v1.module.concept.olmo.attention import ConceptOlmoRMSNorm as ConceptOlmoRMSNorm


# Keep both paths identical, including private helpers and monkeypatch targets.
sys.modules[__name__] = _implementation
