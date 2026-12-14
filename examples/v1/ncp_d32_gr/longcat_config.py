"""NCP-GR/VQ/QB D32 with the original LongCat sqrt(D) input fusion."""

import runpy
from pathlib import Path

from xtuner.v1.module.longcat_ngram import LongCatNgramConfig


base_config = runpy.run_path(str(Path(__file__).with_name("config.py")))
trainer = base_config["trainer"]
# Full NCP-GR backbone, including all experts, GR, VQ, embeddings and LM head.
# The recipe test checks this count using the native model on the meta device.
BASE_PARAMETERS = 15_208_574_720
trainer.model_cfg.longcat_ngram = LongCatNgramConfig(
    max_order=4,
    num_subtables=4,
    vocab_size_ratio=None,
    table_parameter_budget=BASE_PARAMETERS,
    embedding_dim=176,
    amplification="sqrt_hidden",
)
trainer.internal_metrics_cfg.ngram_metrics_interval = 10
ngram = trainer.model_cfg.longcat_ngram
rows, width = ngram.table_shape(trainer.model_cfg.vocab_size, trainer.model_cfg.hidden_size)
table_parameters = sum(rows) * width
projection_parameters = len(rows) * width * trainer.model_cfg.hidden_size
run_contract = {
    **base_config["run_contract"],
    "base_recipe": "ncp_d32_gr",
    "base_parameters": BASE_PARAMETERS,
    "table_parameter_budget": BASE_PARAMETERS,
    "table_parameters": table_parameters,
    "ngram_embedding_dim": width,
    "projection_parameters": projection_parameters,
    "total_parameters": BASE_PARAMETERS + table_parameters + projection_parameters,
}
