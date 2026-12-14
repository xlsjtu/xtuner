"""Hero tokenizer adapter, with its original EOD and encoding behavior."""

from internlm.data.tokenizers.base import BaseTokenizer

from transformers import AutoTokenizer


class Q35Tokenizer(BaseTokenizer):
    """Use the exact frozen fast tokenizer, including its pre-tokenizer
    regex."""

    def __init__(self, model_path, use_bos=True, use_eos=True, **kwargs):
        tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False, use_fast=True
        )
        self._initialize(tokenizer, use_bos=use_bos, use_eos=use_eos)

    @classmethod
    def from_hf(cls, tokenizer, *, use_bos=False, use_eos=True):
        """Reuse the model's loaded tokenizer without selecting another
        backend."""
        result = cls.__new__(cls)
        result._initialize(tokenizer, use_bos=use_bos, use_eos=use_eos)
        return result

    def _initialize(self, tokenizer, *, use_bos, use_eos):
        self.tokenizer = tokenizer
        if not self.tokenizer.is_fast:
            raise ValueError("Qwen3.5 fast tokenizer is required")
        eod_id = self.tokenizer.convert_tokens_to_ids("<|endoftext|>")
        if eod_id != 248044:
            raise ValueError("unexpected Qwen3.5 end-of-document ID")
        super().__init__(
            write_log=False,
            n_words=len(self.tokenizer),
            bos_id=self.tokenizer.bos_token_id,
            eos_id=eod_id,
            pad_id=self.tokenizer.pad_token_id,
            use_bos=use_bos and self.tokenizer.bos_token_id is not None,
            use_eos=use_eos,
        )

    def encode(self, text, use_bos=None, use_eos=None):
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if (self.use_bos if use_bos is None else use_bos) and self.bos_id is not None:
            ids = [self.bos_id] + ids
        if (self.use_eos if use_eos is None else use_eos) and self.eos_id is not None:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids):
        return self.tokenizer.decode(list(ids), skip_special_tokens=False)

    def id_to_piece(self, token_id):
        return self.tokenizer.convert_ids_to_tokens(token_id)

    def get_pieces_positions(self, text):
        offsets = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        return [0] + [right for _, right in offsets]
