"""Public canonical V4 rendering dispatcher; tokenization owns unshifted
labels."""

from .dispatcher import (
    TokenizationError,
    render_inference_prompt,
    render_training_text,
    template_version,
)


__all__ = ["TokenizationError", "render_inference_prompt", "render_training_text", "template_version"]
