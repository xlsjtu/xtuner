"""Optional LongCat input n-gram embeddings."""

from .config import LongCatNgramConfig
from .embedding import LongCatNgramEmbedding, ngram_ids


__all__ = ["LongCatNgramConfig", "LongCatNgramEmbedding", "ngram_ids"]
