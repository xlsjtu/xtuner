"""Optional LongCat input configuration for either NCP architecture.

The same native NCP/Meta models build the module through BaseModel's input contract; no decoder, Meta pool, residual or
router implementation is copied. LongCat remains an optional input composition.
"""

from xtuner.v1.model.moe.qwen3_5_ncp import Qwen3_5_NCPMoEConfig
from xtuner.v1.model.moe.qwen3_5_ncp_meta import Qwen3_5_NCPMetaMoEConfig
from xtuner.v1.module.longcat_ngram import LongCatNgramConfig


class Qwen3_5_NCPLongCatMoEConfig(Qwen3_5_NCPMoEConfig):
    """NCP with one original-token LongCat fusion before its encoder."""

    model_type: str = "qwen3_5_ncp_longcat_moe"
    longcat_ngram: LongCatNgramConfig


class Qwen3_5_NCPMetaLongCatMoEConfig(Qwen3_5_NCPMetaMoEConfig):
    """Partial MetaMoE with the identical input fusion and shared expert
    pools."""

    model_type: str = "qwen3_5_ncp_meta_longcat_moe"
    longcat_ngram: LongCatNgramConfig
