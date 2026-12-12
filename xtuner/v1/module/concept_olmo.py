"""Compatibility alias for :mod:xtuner.v1.module.concept.olmo.stages."""

import sys

from xtuner.v1.module.concept.olmo import stages as _implementation
from xtuner.v1.module.concept.olmo.stages import CheckpointRMSNorm as CheckpointRMSNorm
from xtuner.v1.module.concept.olmo.stages import ConceptQuantizer as ConceptQuantizer
from xtuner.v1.module.concept.olmo.stages import ConceptRoute as ConceptRoute
from xtuner.v1.module.concept.olmo.stages import ConceptStage as ConceptStage
from xtuner.v1.module.concept.olmo.stages import ConceptStageGroup as ConceptStageGroup
from xtuner.v1.module.concept.olmo.stages import DecoderStage as DecoderStage
from xtuner.v1.module.concept.olmo.stages import DecoderStageGroup as DecoderStageGroup
from xtuner.v1.module.concept.olmo.stages import DepthDD as DepthDD
from xtuner.v1.module.concept.olmo.stages import EncoderStage as EncoderStage
from xtuner.v1.module.concept.olmo.stages import EncoderStageGroup as EncoderStageGroup
from xtuner.v1.module.concept.olmo.stages import ResidualRoute as ResidualRoute
from xtuner.v1.module.concept.olmo.stages import _CompiledRouteReduce as _CompiledRouteReduce


# Keep both paths identical, including private helpers and monkeypatch targets.
sys.modules[__name__] = _implementation
