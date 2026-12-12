"""Finalize custom NCP HF metadata using the effective training RoPE
contract."""

from __future__ import annotations

import json
import math
from pathlib import Path


def finalize_ncp_qwen35_hf_export(hf_dir: Path, max_positions: int, rope_parameters: dict) -> None:
    """Update copied remote code and metadata without opening weight tensors.

    Args:
        hf_dir (Path): HF export containing the custom NCP config and model code.
        max_positions (int): Effective training context window.
        rope_parameters (dict): Effective training RoPE parameters.
    """
    hf_dir = Path(hf_dir)
    config_path = hf_dir / "config.json"
    config = json.loads(config_path.read_text())
    if config.get("model_type") not in {"ncp_qwen35_v2", "ncp_qwen35_v3"}:
        raise ValueError("Expected a custom NCP Qwen3.5 HF export")
    parameters = {key: value for key, value in rope_parameters.items() if value is not None}
    rope_type = parameters.get("rope_type", "default")
    if rope_type not in {"default", "yarn"}:
        raise ValueError(f"Unsupported NCP MLA RoPE: {rope_type}")
    if rope_type == "yarn":
        factor = float(parameters["factor"])
        if factor < 1 or int(parameters["original_max_position_embeddings"]) <= 0:
            raise ValueError("Invalid YaRN factor/original window")
        mscale, mscale_all_dim = parameters.get("mscale"), parameters.get("mscale_all_dim")
        attention_factor = 1 + 0.1 * math.log(factor)
        if mscale and mscale_all_dim:
            attention_factor = (1 + 0.1 * mscale * math.log(factor)) / (1 + 0.1 * mscale_all_dim * math.log(factor))
        parameters["attention_factor"] = attention_factor
    model_path = hf_dir / "modeling_ncp_qwen35_v2.py"
    model_text = model_path.read_text()
    if "# NCP_YARN_EXPORT_V1" not in model_text:
        start = model_text.index("def _apply_partial_rope(")
        end = model_text.index("\n\nclass MUDDQKNormedMLA", start)
        snippet = Path(__file__).with_name("_ncp_qwen35_hf_rope.py.txt").read_text().rstrip()
        model_text = model_text[:start] + snippet + model_text[end:]
    compile(model_text, str(model_path), "exec")
    custom_config_path = hf_dir / "configuration_ncp_qwen35_v2.py"
    custom_config_text = custom_config_path.read_text()
    if "# NCP_YARN_CONFIG_V1" not in custom_config_text:
        initialization = """        # NCP_YARN_CONFIG_V1: Transformers validates RoPE inside super().__init__.
        self.max_position_embeddings = int(max_position_embeddings)
        rope_parameters = kwargs.pop("rope_parameters", None)
        legacy_rope = kwargs.pop("rope_scaling", None)
        if rope_parameters or legacy_rope:
            self.rope_parameters = dict(rope_parameters or legacy_rope)
            self.partial_rotary_factor = float(kwargs.get("partial_rotary_factor", rotary_percent))
"""
        custom_config_text = custom_config_text.replace(
            "        super().__init__(**kwargs)",
            initialization + "        super().__init__(**kwargs)",
            1,
        )
    compile(custom_config_text, str(custom_config_path), "exec")
    config["max_position_embeddings"] = int(max_positions)
    config["rotary_base"] = float(parameters.get("rope_theta", config["rotary_base"]))
    config["rope_theta"] = config["rotary_base"]
    config["partial_rotary_factor"] = float(parameters.get("partial_rotary_factor", config["rotary_percent"]))
    config["rope_parameters"] = parameters
    config["rope_scaling"] = dict(parameters) if rope_type != "default" else None
    if "original_max_position_embeddings" in parameters:
        config["original_max_position_embeddings"] = parameters["original_max_position_embeddings"]
    tokenizer_path = hf_dir / "tokenizer_config.json"
    tokenizer = json.loads(tokenizer_path.read_text()) if tokenizer_path.exists() else None
    if tokenizer is not None:
        tokenizer["model_max_length"] = int(max_positions)
    # Validate all input/code before publishing any changes. Weights are never touched.
    model_path.write_text(model_text)
    custom_config_path.write_text(custom_config_text)
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    if tokenizer is not None:
        tokenizer_path.write_text(json.dumps(tokenizer, indent=2, ensure_ascii=False) + "\n")
