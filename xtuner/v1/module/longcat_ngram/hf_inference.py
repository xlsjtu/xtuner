"""Text-only Qwen3.5 HF inference using the same LongCat weights and hash.

Use this loader for XTuner's LongCat exports. A stock Qwen loader alone cannot interpret the additional row chunks or
apply the input embedding branch.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast
from uuid import uuid4

import torch
from safetensors import safe_open
from torch import nn

from transformers import AutoConfig, DynamicCache, PreTrainedModel

from .checkpoint import load_table_chunks
from .config import LongCatNgramConfig
from .embedding import LongCatNgramEmbedding
from .inference import NgramInferenceSession


class LongCatCache(DynamicCache):
    """HF attention/GDN state plus request-owned CPU n-gram history."""

    def __init__(self, config: Any) -> None:
        super().__init__(config=config)
        self.ngram_context: torch.Tensor | None = None

    def reorder_cache(self, beam_idx: torch.Tensor) -> None:
        """Reorder both decoder state and n-gram history."""
        super().reorder_cache(beam_idx)
        if self.ngram_context is not None:
            self.ngram_context = self.ngram_context.index_select(0, beam_idx.cpu())

    def batch_repeat_interleave(self, repeats: int) -> None:
        """Expand history with the decoder batch."""
        super().batch_repeat_interleave(repeats)
        if self.ngram_context is not None:
            self.ngram_context = self.ngram_context.repeat_interleave(repeats, dim=0)

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        """Select the remaining requests in both caches."""
        super().batch_select_indices(indices)
        if self.ngram_context is not None:
            self.ngram_context = self.ngram_context.index_select(0, indices.cpu())

    def crop(self, max_length: int) -> None:
        """Reject speculative rollback until the n-gram history is
        transactional."""
        raise NotImplementedError("LongCat speculative cache rollback is not implemented.")


class LongCatHFModel(nn.Module):
    """HF Dense/MoE backbone with CPU prefetch and explicit request caches.

    Args:
        backbone (Module): Loaded Qwen3.5 or Qwen3.5-MoE causal language model.
        ngram (LongCatNgramEmbedding): Loaded module with matching vocabulary/width.
        cpu_prefetch (bool): Keep the full table in CPU memory.
    """

    def __init__(self, backbone: PreTrainedModel, ngram: LongCatNgramEmbedding, cpu_prefetch: bool = True) -> None:
        super().__init__()
        self.backbone, self.ngram = backbone.eval(), ngram.eval()
        self.config = backbone.config
        self.device = cast(torch.Tensor, backbone.get_input_embeddings().weight).device
        self.dtype = cast(torch.Tensor, backbone.get_input_embeddings().weight).dtype
        self.session = NgramInferenceSession(ngram, self.device, self.dtype) if cpu_prefetch else None
        self.eval()

    @classmethod
    def from_pretrained(
        cls,
        path: str | Path,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        cpu_prefetch: bool = True,
        attn_implementation: str = "sdpa",
    ) -> "LongCatHFModel":
        """Load an XTuner export, streaming bounded row chunks into the CPU
        table.

        Args:
            path (str | Path): Export containing config, index and longcat_ngram.json.
            device (str | torch.device): Backbone and projection device.
            dtype (torch.dtype): Inference precision for both table payload and backbone.
            cpu_prefetch (bool): Select CPU-resident lookup instead of device-resident lookup.
            attn_implementation (str): HF full-attention implementation.

        Returns:
            LongCatHFModel: Ready-to-use text inference wrapper.
        """
        from transformers import Qwen3_5ForCausalLM, Qwen3_5MoeForCausalLM

        path = Path(path)
        metadata = json.loads((path / "longcat_ngram.json").read_text())
        if metadata["format"] != "longcat-row-chunks-v1":
            raise ValueError("Unknown LongCat checkpoint format.")
        hf_config = AutoConfig.from_pretrained(path).get_text_config()
        classes = {"qwen3_5_text": Qwen3_5ForCausalLM, "qwen3_5_moe_text": Qwen3_5MoeForCausalLM}
        if hf_config.model_type not in classes:
            raise ValueError("The LongCat HF loader supports Qwen3.5 Dense and MoE text backbones.")
        index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
        prefix = metadata["prefix"]
        # Exclude row-only files from the backbone loader entirely. In particular,
        # do not ask HF to materialize a giant table as unexpected model weights.
        backbone_index = {key: value for key, value in index.items() if not key.startswith(prefix)}
        with TemporaryDirectory(prefix="longcat-backbone-") as temporary:
            directory = Path(temporary)
            hf_config.save_pretrained(directory)
            for filename in set(backbone_index.values()):
                target = directory / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to((path / filename).resolve())
            (directory / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": backbone_index, "metadata": {}})
            )
            backbone, loading = classes[hf_config.model_type].from_pretrained(
                directory,
                config=hf_config,
                dtype=dtype,
                attn_implementation=attn_implementation,
                key_mapping={r"^model\.language_model\.": "model."},
                output_loading_info=True,
            )
        if loading["missing_keys"] or loading.get("mismatched_keys"):
            raise ValueError(f"Incomplete Qwen backbone checkpoint: {loading['missing_keys']}")
        backbone.to(device).eval()
        architecture = metadata["architecture"]
        if hf_config.hidden_size != architecture["hidden_size"] or hf_config.vocab_size != architecture["vocab_size"]:
            raise ValueError("LongCat architecture does not match the Qwen backbone.")
        with torch.device("meta"):
            module = LongCatNgramEmbedding(
                LongCatNgramConfig(**metadata["config"]),
                architecture["vocab_size"],
                architecture["hidden_size"],
                architecture["eos_token_id"],
                architecture["pad_token_id"],
            )
        if module.architecture() != architecture:
            raise ValueError("LongCat configuration differs from its checkpoint architecture.")
        # Never materialize an intermediate full FP32 table during inference load.
        module.table.weight = nn.Parameter(
            torch.empty(
                module.table.rows,
                module.width,
                device="cpu" if cpu_prefetch else device,
                dtype=dtype,
            ),
            requires_grad=False,
        )
        for submodule in (module.projections, module.output_norm):
            submodule.to(dtype=dtype).to_empty(device=device)
        module.architecture_fingerprint = module._fingerprint().to(device)

        def load(key: str) -> torch.Tensor:
            with safe_open(path / index[key], framework="pt", device="cpu") as file:
                return file.get_tensor(key)

        fingerprint = load(prefix + "architecture_fingerprint")
        if not torch.equal(fingerprint.cpu(), module._fingerprint()):
            raise ValueError("LongCat checkpoint fingerprint does not match its architecture metadata.")
        load_table_chunks(module.table, prefix + "table.weight", index, load)
        with torch.no_grad():
            for name, parameter in module.named_parameters():
                if name != "table.weight":
                    parameter.copy_(load(prefix + name))
        return cls(backbone, module, cpu_prefetch=cpu_prefetch)

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: LongCatCache | None = None,
        use_cache: bool = True,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Any:
        """Run prefill or decode, keeping n-gram history with the caller's
        cache."""
        if self.training:
            raise RuntimeError("LongCatHFModel is an inference adapter; use XTuner for training.")
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("Expected nonempty batch-major token IDs.")
        if attention_mask is not None and not bool(attention_mask.all()):
            raise ValueError("Use unpadded requests; padded/prefix-cache scheduling needs a serving-engine adapter.")
        if any(kwargs.get(key) is not None for key in ("inputs_embeds", "pixel_values", "pixel_values_videos")):
            raise ValueError("LongCatHFModel requires text token IDs.")
        cache = past_key_values
        if cache is not None and not isinstance(cache, LongCatCache):
            raise ValueError("Use LongCatCache so decoder and n-gram histories stay aligned.")
        if cache is None and use_cache:
            cache = LongCatCache(self.config)
        tokens_cpu = input_ids.detach().cpu()
        history = None if cache is None else cache.ngram_context
        context = tokens_cpu if history is None else torch.cat((history, tokens_cpu), dim=1)
        requests = tuple(f"{uuid4().hex}:{index}" for index in range(input_ids.shape[0]))
        handle = None if self.session is None else self.session.prefetch(context, requests)
        try:
            # This work overlaps CPU hashing/gather/H2D, before the first decoder layer.
            base = self.backbone.get_input_embeddings()(input_ids.to(self.device))
            if handle is not None:
                rows = handle.wait()[:, -input_ids.shape[1] :]
                fused = self.ngram.fuse(base, rows)
            else:
                ids = self.ngram.hash(context.to(self.device))[:, -input_ids.shape[1] :]
                fused = self.ngram(base, ids)
            output = self.backbone(
                input_ids=None,
                inputs_embeds=fused,
                past_key_values=cache,
                use_cache=use_cache,
                attention_mask=attention_mask,
                **kwargs,
            )
            if cache is not None:
                cache.ngram_context = context[:, -(self.ngram.config.max_order - 1) :].clone()
            return output
        finally:
            if self.session is not None and handle is not None:
                handle.wait()
                self.session.retire(requests)

    @torch.inference_mode()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 32) -> torch.Tensor:
        """Greedy text generation with native HF attention/GDN caching."""
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be nonnegative.")
        result, current, cache = input_ids.to(self.device), input_ids.to(self.device), None
        eos = self.config.eos_token_id
        eos_ids: list[int] = [eos] if isinstance(eos, int) else (eos or [])
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=self.device)
        for _ in range(max_new_tokens):
            output = self(current, past_key_values=cache, logits_to_keep=1)
            cache = output.past_key_values
            current = output.logits[:, -1].argmax(-1, keepdim=True)
            if eos_ids:
                current = torch.where(finished[:, None], eos_ids[0], current)
            result = torch.cat((result, current), dim=1)
            for token in eos_ids:
                finished |= current[:, 0] == token
            if bool(finished.all()):
                break
        return result

    def close(self) -> None:
        """Drain pending CPU transfers when the inference replica is
        retired."""
        if self.session is not None:
            self.session.close()
