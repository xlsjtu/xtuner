"""Shared online loader configuration for a model recipe's OBFD comparison."""

from typing import Literal

from xtuner.v1.datasets.interntrain import HNativeDataloaderConfig


def build_dataloader(
    source_root: str,
    config_path: str,
    *,
    packing: Literal["native_pad", "obfd"] = "obfd",
    text_replay_encoding: Literal["full", "lazy"] = "full",
    context_length: int = 8192,
    sequence_parallel_size: int = 1,
) -> HNativeDataloaderConfig:
    """Vary packing and text encoding while keeping other loader settings fixed."""
    return HNativeDataloaderConfig(
        source_root=source_root,
        config_path=config_path,
        context_length=context_length,
        sequence_parallel_size=sequence_parallel_size,
        packing=packing,
        text_replay_encoding=text_replay_encoding,
        obfd_buffer_tokens=65536,
        obfd_buffer_documents=256,
        lazy_text_chunk_chars=32768,
        workers=2,
        prefetch_factor=3,
    )
