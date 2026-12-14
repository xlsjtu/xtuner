"""CPU numerical and retained-storage regressions for chunked ConceptLM auxiliary losses.

The private reference functions preserve the pre-optimization algorithms. They
are intentionally independent of the optimized quantizer and MSE implementations.
"""

from collections.abc import Callable
from dataclasses import dataclass
from itertools import accumulate

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss.conceptlm_loss import ConceptLMLossConfig, ConceptLMLossContext, auxiliary_numerators
from xtuner.v1.module.concept_quantizer import quantize_concepts
from xtuner.v1.module.concept_sequence import next_concept_mse


class TestConceptAuxMemory:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
    @pytest.mark.parametrize("mask_mode", ["none", "mixed", "empty"])
    def test_quantizer_values_and_gradients(self, dtype: torch.dtype, mask_mode: str) -> None:
        generator = torch.Generator(device="cpu").manual_seed(157)
        x = torch.randn(2, 17, 12, dtype=dtype, device="cpu", generator=generator).transpose(0, 1)
        codebook = torch.randn(3, 7, 4, dtype=dtype, device="cpu", generator=generator)
        mask = None if mask_mode == "none" else torch.rand(17, 2, device="cpu", generator=generator) > 0.35
        if mask_mode == "empty":
            mask.zero_()
        outcomes = []
        for function in (_reference_quantize_concepts, quantize_concepts):
            inputs = x.detach().requires_grad_()
            codes = codebook.detach().clone().requires_grad_()
            result = function(inputs, codes, mask, commitment_cost=0.25)
            objective = result.loss * 0.37 + result.vectors.square().mean() * 0.13
            outcomes.append((result, torch.autograd.grad(objective, (inputs, codes))))
        reference, optimized = outcomes
        assert torch.equal(reference[0].code_ids, optimized[0].code_ids)
        assert torch.equal(reference[0].vectors, optimized[0].vectors)
        _assert_close(reference[0].numerator, optimized[0].numerator, dtype)
        _assert_close(reference[0].count, optimized[0].count, dtype)
        for expected, actual in zip(reference[1], optimized[1], strict=True):
            _assert_close(expected, actual, dtype)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
    @pytest.mark.parametrize("lengths", [[1, 5, 2, 9], [1, 1, 1], [17]])
    @pytest.mark.parametrize("mask_mode", ["none", "mixed", "empty"])
    def test_document_mse_values_and_gradients(self, dtype: torch.dtype, lengths: list[int], mask_mode: str) -> None:
        generator = torch.Generator(device="cpu").manual_seed(312)
        count = sum(lengths)
        predicted = torch.randn(count, 2, 12, dtype=dtype, device="cpu", generator=generator).transpose(0, 1)
        target = torch.randn(count, 2, 12, dtype=dtype, device="cpu", generator=generator).transpose(0, 1)
        assert not predicted.is_contiguous() and not target.is_contiguous()
        mask = None if mask_mode == "none" else torch.rand(2, count, device="cpu", generator=generator) > 0.3
        if mask_mode == "empty":
            mask.zero_()
        outcomes = []
        for function in (_reference_next_concept_mse, next_concept_mse):
            inputs = predicted.detach().requires_grad_()
            targets = target.detach().requires_grad_()
            numerator, valid = function(inputs, targets, lengths, mask)
            gradients = torch.autograd.grad(numerator * 0.17, (inputs, targets))
            outcomes.append((numerator, valid, gradients))
        reference, optimized = outcomes
        _assert_close(reference[0], optimized[0], dtype)
        _assert_close(reference[1], optimized[1], dtype)
        for expected, actual in zip(reference[2], optimized[2], strict=True):
            _assert_close(expected, actual, dtype)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
    @pytest.mark.parametrize("supplied_prediction", [False, True])
    def test_combined_loss_gradients_and_detached_targets(self, dtype: torch.dtype, supplied_prediction: bool) -> None:
        generator = torch.Generator(device="cpu").manual_seed(9)
        lengths = [1, 5, 2, 9]
        count = sum(lengths)
        concept = torch.randn(1, count, 12, dtype=dtype, device="cpu", generator=generator)
        predicted = torch.randn(concept.shape, dtype=dtype, device="cpu", generator=generator)
        codebook = torch.randn(3, 7, 4, dtype=dtype, device="cpu", generator=generator)
        mask = torch.rand(1, count * 4, device="cpu", generator=generator) > 0.3
        boundaries = [0]
        for length in lengths:
            boundaries.append(boundaries[-1] + length * 4)
        outcomes = []
        for function in (_reference_auxiliary_numerators, auxiliary_numerators):
            inputs = concept.detach().clone().requires_grad_()
            predictions = predicted.detach().clone().requires_grad_()
            codes = codebook.detach().clone().requires_grad_()
            weight = torch.ones(12, dtype=dtype, device="cpu", requires_grad=True)
            hlm = F.rms_norm(predictions, (12,), weight, 1e-6) if supplied_prediction else None
            vq, hlm_loss = function(
                inputs,
                predictions,
                tuple(codes),
                mask,
                boundaries,
                hlm_prediction=hlm,
            )
            loss = 4 * (0.7 * vq + 0.2 * hlm_loss) / mask.sum()
            gradients = torch.autograd.grad(loss, (inputs, predictions, codes, weight), allow_unused=True)
            assert gradients[0] is None, "Detached target started receiving gradients"
            outcomes.append((loss, gradients))
        _assert_close(outcomes[0][0], outcomes[1][0], dtype)
        for expected, actual in zip(outcomes[0][1], outcomes[1][1], strict=True):
            _assert_close(expected, actual, dtype)

    @pytest.mark.parametrize("lengths", [[8, 12], [1, 5, 9]])
    def test_context_handles_document_padding(self, lengths: list[int]) -> None:
        boundaries = torch.tensor([0, *accumulate(lengths)], dtype=torch.int32)
        labels = torch.arange(sum(lengths)).unsqueeze(0)
        labels[:, boundaries[:-1].long()] = -100
        sequence = SequenceContext(
            input_ids=torch.zeros_like(labels),
            cu_seq_lens_q=boundaries,
            cu_seq_lens_k=boundaries,
            max_length_q=max(lengths),
            max_length_k=max(lengths),
        )
        config = ConceptLMLossConfig()
        context = config.build({"seq_ctx": sequence, "shifted_labels": labels})
        [context] = ConceptLMLossContext.build_batches([context])
        padded_lengths = [max(8, -(-length // 4) * 4) for length in lengths]
        generator = torch.Generator(device="cpu").manual_seed(41)
        concept = torch.randn(1, sum(padded_lengths) // 4, 12, generator=generator)
        predicted = torch.randn(concept.shape, generator=generator)
        codebooks = torch.randn(3, 7, 4, generator=generator)

        actual, _ = context(concept, predicted, tuple(codebooks))
        vq, hlm = _reference_auxiliary_numerators(
            concept,
            predicted,
            tuple(codebooks),
            labels.ne(-100),
            boundaries.tolist(),
            concept_lengths=[length // 4 for length in padded_lengths],
        )
        expected = 4 * (vq + hlm) / labels.ne(-100).sum()
        torch.testing.assert_close(actual, expected)

    def test_chunking_reduces_retained_fp32_storage(self) -> None:
        before = _retained_fp32(_reference_next_concept_mse)
        after = _retained_fp32(next_concept_mse)
        assert after < before, (before, after)

    @pytest.fixture(autouse=True)
    def _chunk_size(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("NCP_AUX_LOSS_CHUNK_SIZE", "3")


def _assert_close(expected: Tensor | None, actual: Tensor | None, dtype: torch.dtype) -> None:
    if expected is None or actual is None:
        assert expected is actual
        return
    tolerance = 0.02 if dtype == torch.bfloat16 else 3e-5
    torch.testing.assert_close(expected, actual, rtol=tolerance, atol=tolerance * 0.1)


def _retained_fp32(
    function: Callable[[Tensor, Tensor, list[int], Tensor | None], tuple[Tensor, Tensor]],
) -> int:
    generator = torch.Generator(device="cpu").manual_seed(513)
    predicted = torch.randn(1, 129, 64, dtype=torch.bfloat16, device="cpu", generator=generator, requires_grad=True)
    target = torch.randn(predicted.shape, dtype=predicted.dtype, device="cpu", generator=generator, requires_grad=True)
    saved = {}

    def pack(tensor: Tensor) -> Tensor:
        if tensor.dtype == torch.float32 and tensor.numel():
            saved[tensor.untyped_storage().data_ptr()] = tensor.untyped_storage().nbytes()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        numerator, _ = function(predicted, target, [65, 64], None)
    numerator.backward()
    return sum(saved.values())


# Frozen dense reference formulas; do not replace these with optimized helpers.
@dataclass
class _ReferenceQuantizedConcepts:
    vectors: Tensor
    code_ids: Tensor
    loss: Tensor
    numerator: Tensor
    count: Tensor


def _reference_quantize_concepts(
    concept_hidden: Tensor, codebook: Tensor, concept_mask: Tensor | None = None, *, commitment_cost: float = 0.25
) -> _ReferenceQuantizedConcepts:
    if codebook.ndim != 3 or any((size <= 0 for size in codebook.shape)):
        raise ValueError("codebook must have shape [num_codebooks, codebook_size, head_dim]")
    (num_codebooks, codebook_size, head_dim) = codebook.shape
    hidden_size = num_codebooks * head_dim
    if concept_hidden.dim() != 3 or concept_hidden.shape[-1] != hidden_size:
        raise ValueError(f"concept_hidden must have shape [S, B, {hidden_size}], got {tuple(concept_hidden.shape)}")
    (concept_seq, batch_size, _) = concept_hidden.shape
    inputs = concept_hidden.reshape(concept_seq, batch_size, num_codebooks, head_dim)
    distances = (
        inputs.float().square().sum(dim=-1, keepdim=True)
        - 2.0 * torch.einsum("sbhd,hkd->sbhk", inputs.float(), codebook.float())
        + codebook.float().square().sum(dim=-1).view(1, 1, num_codebooks, codebook_size)
    )
    code_ids = torch.argmin(distances, dim=-1)
    heads = [
        codebook[idx].index_select(0, code_ids[..., idx].reshape(-1)).reshape(concept_seq, batch_size, head_dim)
        for idx in range(num_codebooks)
    ]
    quantized = torch.stack(heads, dim=2).reshape_as(concept_hidden).to(concept_hidden.dtype)
    per_tensor = F.mse_loss(quantized.float(), concept_hidden.detach().float(), reduction="none").mean(dim=-1)
    per_tensor = per_tensor + commitment_cost * F.mse_loss(
        quantized.detach().float(), concept_hidden.float(), reduction="none"
    ).mean(dim=-1)
    if concept_mask is None:
        numerator = per_tensor.sum()
        count = concept_hidden.new_tensor(per_tensor.numel(), dtype=torch.float32)
    else:
        if concept_mask.dtype != torch.bool or tuple(concept_mask.shape) != (concept_seq, batch_size):
            raise ValueError("concept_mask must be a bool tensor shaped [concept_seq, batch]")
        numerator = per_tensor.masked_select(concept_mask).sum()
        count = concept_mask.sum().to(dtype=torch.float32)
    loss = numerator / count.clamp_min(1.0)
    return _ReferenceQuantizedConcepts(quantized, code_ids, loss, numerator, count)


def _reference_shift_concepts_left(concept_states: Tensor, concept_lengths: list[int]) -> Tensor:
    shifted: list[Tensor] = []
    start = 0
    for length in concept_lengths:
        state = concept_states[:, start : start + length]
        start += length
        if length == 1:
            document = state
        else:
            document = torch.cat((state[:, 1:], torch.zeros_like(state[:, :1])), dim=1)
        shifted.append(document)
    if len(shifted) == 1:
        return shifted[0].contiguous()
    return torch.cat(shifted, dim=1)


def _reference_successor_mask(concept_lengths: list[int], batch_size: int, device: torch.device) -> Tensor:
    mask: list[Tensor] = []
    for length in concept_lengths:
        valid = torch.zeros(batch_size, length, dtype=torch.bool, device=device)
        if length > 1:
            valid[:, :-1] = True
        mask.append(valid)
    if len(mask) == 1:
        return mask[0]
    return torch.cat(mask, dim=1)


def _reference_next_concept_mse(
    predicted: Tensor, target: Tensor, concept_lengths: list[int], valid_mask: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    if predicted.shape != target.shape or predicted.ndim != 3:
        raise ValueError("HLM predictions and targets must have matching [B, S, H] shapes")
    if any((length <= 0 for length in concept_lengths)) or sum(concept_lengths) != target.shape[1]:
        raise ValueError("Concept lengths must cover the HLM sequence")
    target_successor = _reference_shift_concepts_left(target, concept_lengths)
    valid = _reference_successor_mask(concept_lengths, target.shape[0], target.device)
    if valid_mask is not None:
        if valid_mask.dtype != torch.bool or valid_mask.shape != target.shape[:2]:
            raise ValueError("HLM valid_mask must be bool with shape [B, S]")
        valid &= _reference_shift_concepts_left(valid_mask, concept_lengths)
    per_concept = F.mse_loss(predicted.float(), target_successor.float(), reduction="none").mean(dim=-1)
    return (per_concept.masked_select(valid).sum(), valid.sum().to(torch.float32))


def _reference_auxiliary_numerators(
    concept: Tensor,
    predicted: Tensor,
    codebooks: tuple[Tensor, ...],
    mask: Tensor,
    boundaries: list[int],
    *,
    chunk_size: int = 4,
    commitment_cost: float = 0.25,
    norm_eps: float = 1e-06,
    hlm_prediction: Tensor | None = None,
    concept_lengths: list[int] | None = None,
) -> tuple[Tensor, Tensor]:

    def norm(value: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(value, (value.shape[-1],), eps=norm_eps)

    document_lengths = [end - start for (start, end) in zip(boundaries, boundaries[1:])]
    if concept_lengths is None:
        concept_lengths = [length // chunk_size for length in document_lengths]
    if len(concept_lengths) != len(document_lengths):
        raise ValueError("concept_lengths must match the number of documents")
    valid_parts: list[torch.Tensor] = []
    for (start, end), original_length, concept_len in zip(
        zip(boundaries, boundaries[1:]), document_lengths, concept_lengths, strict=True
    ):
        if original_length <= 0:
            raise ValueError("ConceptLM documents must be non-empty")
        doc_mask = mask[:, start:end].bool()
        padded_length = concept_len * chunk_size
        if padded_length < original_length:
            raise ValueError("concept_lengths do not cover their source documents")
        if padded_length > original_length:
            doc_mask = F.pad(doc_mask, (0, padded_length - original_length), value=False)
        valid_parts.append(doc_mask.reshape(mask.shape[0], concept_len, chunk_size).any(-1))
    valid = torch.cat(valid_parts, dim=1)
    vq_input = norm(concept.detach())
    quantized = _reference_quantize_concepts(
        vq_input.transpose(0, 1), torch.stack(tuple(codebooks)), valid.transpose(0, 1), commitment_cost=commitment_cost
    )
    target = norm(concept).detach()
    hlm_input = norm(predicted) if hlm_prediction is None else hlm_prediction
    (hlm_num, _) = _reference_next_concept_mse(hlm_input, target, concept_lengths, valid_mask=valid)
    return (quantized.numerator, hlm_num)
