# Copyright (c) OpenMMLab. All rights reserved.
"""NCP topology, numerical contracts and optional distributed CUDA smoke tests.

CPU references substitute attention/expert kernels and CUDA streams; production NCP orchestration and losses remain.
Structural FSDP/DCP tests retain eager layer substitutes. Separate CUDA tests use production KDA, experts and
TrainEngine, including a real hybrid Muon/DCP next-update check.
"""

import math
import os
from collections.abc import Callable
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from pydantic import ValidationError
from torch import nn

from xtuner.v1.config import AdamWConfig, FSDPConfig, GenerateConfig, MuonConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss import (
    BalancingLossConfig,
    BalancingLossContext,
    CELossConfig,
    LMHeadLossContext,
    ZLossConfig,
    ZLossContext,
)
from xtuner.v1.loss.ce_loss import CELossKwargs
from xtuner.v1.model import get_model_config
from xtuner.v1.model.moe.moe import MoE
from xtuner.v1.model.moe.ncp_moe import (
    ConceptLMQwen35MoE,
    ConceptLMQwen35MoEConfig,
    ConceptLMQwen35MoEGR,
    ConceptLMQwen35MoEGRConfig,
    ncp_depths,
)
from xtuner.v1.module.attention import KDAConfig, MHAConfig
from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEDecoderLayer
from xtuner.v1.module.longcat_ngram import LongCatNgramConfig
from xtuner.v1.module.moe_backend import SonicMoEBackendConfig
from xtuner.v1.module.mtp import MTPConfig
from xtuner.v1.module.residual.gated_residual import GatedResidualBlock, GRConfig, GRContext
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.utils import ForwardState


def tiny_config(**overrides):
    values = dict(
        num_hidden_layers=3,
        concept_encoder_layers=1,
        concept_predictor_layers=1,
        concept_decoder_layers=1,
        vocab_size=13,
        hidden_size=8,
        concept_num_codebooks=2,
        concept_codebook_size=4,
        concept_chunk_size=2,
        rms_norm_type="default",
        compile_cfg=False,
        n_routed_experts=3,
        n_shared_experts=0,
        num_experts_per_tok=1,
        moe_intermediate_size=8,
        attention=MHAConfig(num_attention_heads=2, num_key_value_heads=1, head_dim=4),
        linear_attention=KDAConfig(num_heads=2, head_dim=4),
        rope_parameters_cfg=RopeParametersConfig(rope_type="default"),
        balancing_loss_cfg=BalancingLossConfig(balancing_loss_alpha=0.03, balancing_loss_global_average=False),
        z_loss_cfg=ZLossConfig(z_loss_alpha=0.02, z_loss_global_average=False),
    )
    values.update(overrides)
    if (
        values.get("gr_config") is not None
        or values.get("concept_main_streams")
        or values.get("concept_main_stream_vq")
    ):
        values.setdefault("concept_main_streams", True)
        values.setdefault("concept_main_stream_vq", True)
        return ConceptLMQwen35MoEGRConfig(**values)
    for key in ("gr_config", "concept_main_streams", "concept_main_stream_vq"):
        values.pop(key, None)
    return ConceptLMQwen35MoEConfig(**values)


class EagerLayer(nn.Module):
    def __init__(self, hidden, experts, gr_config=None):
        super().__init__()
        self.gr = GatedResidualBlock(hidden, gr_config) if gr_config is not None else None
        self.proj = nn.Linear(hidden, hidden)
        self.router = nn.Linear(hidden, experts, bias=False)

    def forward(self, hidden, *, position_embeddings, seq_ctx):
        if isinstance(hidden, list):
            outputs = [
                self.forward(value, position_embeddings=positions, seq_ctx=context)
                for value, positions, context in zip(hidden, position_embeddings, seq_ctx, strict=True)
            ]
            return {key: [output[key] for output in outputs] for key in outputs[0]}
        values, route = self.gr.read(hidden) if self.gr is not None else (hidden, None)
        logits = self.router(values.flatten(0, 1))
        weights = logits.softmax(-1)
        update = torch.tanh(self.proj(values) + 0.01 * position_embeddings[0])
        return dict(
            hidden_states=self.gr.write(hidden, update, route) if self.gr is not None else hidden + update,
            router_logits=logits,
            router_weights=weights,
            router_topk_ids=weights.argmax(-1, keepdim=True),
        )


class EagerRope(nn.Module):
    def forward(self, hidden, positions):
        return positions.unsqueeze(-1).to(hidden), positions.unsqueeze(-1).to(hidden)


class EagerNcp(ConceptLMQwen35MoE):
    def build_layers(self, config):
        return nn.ModuleDict(
            {
                str(i): EagerLayer(
                    config.hidden_size,
                    config.n_routed_experts,
                    None
                    if getattr(config, "concept_main_streams", False) and i in self.predictor_indices
                    else getattr(config, "gr_config", None),
                )
                for i in range(config.num_hidden_layers)
            }
        )

    def build_rotary_embedding(self, config):
        return EagerRope()

    def __init__(self, config):
        super().__init__(config)
        if not isinstance(config, ConceptLMQwen35MoEGRConfig):
            self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self._init_load_spec()


class EagerGRNcp(EagerNcp, ConceptLMQwen35MoEGR):
    """Substitute only compute kernels while exercising the GR implementation."""


@pytest.fixture
def model_factory(monkeypatch):
    monkeypatch.setattr(torch.cuda, "Stream", lambda *args, **kwargs: None)

    def build(**overrides):
        torch.manual_seed(21)
        config = tiny_config(**overrides)
        return (EagerGRNcp if isinstance(config, ConceptLMQwen35MoEGRConfig) else EagerNcp)(config)

    return build


def sequence(hidden):
    bounds = torch.tensor([0, 4, 8], dtype=torch.int32)
    return SequenceContext(
        input_ids=None,
        inputs_embeds=hidden,
        cu_seq_lens_q=bounds,
        cu_seq_lens_k=bounds,
        max_length_q=4,
        max_length_k=4,
        position_ids=torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]], device=hidden.device),
        device=hidden.device,
    )


def contexts(model, labels):
    lms = [LMHeadLossContext(model.config.lm_loss_cfg, CELossKwargs(shifted_labels=item.clone())) for item in labels]
    LMHeadLossContext.build_batches(lms)
    bals = BalancingLossContext.build_batches([model.config.balancing_loss_cfg.build() for _ in labels])
    zs = ZLossContext.build_batches([model.config.z_loss_cfg.build() for _ in labels])
    return [dict(lm=lm, balancing=bal, z_loss=z, mtp=None) for lm, bal, z in zip(lms, bals, zs, strict=True)]


@pytest.mark.parametrize("packed", [False, True])
def test_gr_longcat_input_matches_explicit_fusion_and_gradients(model_factory, packed):
    model = model_factory(
        gr_config=GRConfig(),
        concept_batch_towers=True,
        concept_pack_towers=packed,
        eos_token_id=2,
        longcat_ngram=LongCatNgramConfig(table_parameter_budget=2000, embedding_dim=2),
    )
    model.longcat_ngram.initialize()
    reference = deepcopy(model)
    reference_module = reference.longcat_ngram
    reference.longcat_ngram = None
    documents = (torch.tensor([[1, 3, 2, 4]]), torch.tensor([[5, 6, 7, 8]]))
    seqs = [SequenceContext.from_input_ids(documents, device="cpu") for _ in range(2)]
    labels = [torch.tensor([[1, 2, 3, 4, 5, 6, 7, -100]]) for _ in seqs]
    ref_seqs = []
    for _ in seqs:
        # Reference performs the source recipe's sequential fusion per document.
        fused = []
        for tokens in documents:
            value = reference.embed_tokens(tokens)
            rows = reference_module.table(reference_module.hash(tokens), value.dtype)
            for i, projection in enumerate(reference_module.projections):
                value = value + projection(rows[..., i, :])
            fused.append(value / 13 * math.sqrt(model.config.hidden_size))
        ctx = SequenceContext.from_input_ids(documents, device="cpu")
        ctx.input_ids = None
        ctx.inputs_embeds = torch.cat(fused, dim=1)
        ref_seqs.append(ctx)

    def forward(net, inputs):
        losses = contexts(net, labels)
        if packed:
            # Router z-loss disables tower packing; the production QB recipe has none.
            for loss in losses:
                loss["z_loss"] = None
        return net(inputs, losses)

    tower_contexts = []
    handle = model.layers["0"].register_forward_pre_hook(
        lambda module, args, kwargs: tower_contexts.append(kwargs["seq_ctx"]), with_kwargs=True
    )
    try:
        actual = forward(model, seqs)
    finally:
        handle.remove()
    assert len(tower_contexts) == 1
    if packed:
        assert tower_contexts[0].cu_seq_lens_q.tolist() == [0, 4, 8, 12, 16]
    else:
        for actual_ctx, original_ctx in zip(tower_contexts[0], seqs, strict=True):
            assert actual_ctx.input_ids is original_ctx.input_ids
            assert actual_ctx.cu_seq_lens_q is original_ctx.cu_seq_lens_q
    expected = forward(reference, ref_seqs)
    torch.testing.assert_close(actual.loss, expected.loss)
    torch.testing.assert_close(actual.logits, expected.logits)
    (actual.loss + actual.balancing_loss).backward()
    (expected.loss + expected.balancing_loss).backward()
    parameters = dict(reference.named_parameters())
    parameters.update({f"longcat_ngram.{k}": p for k, p in reference_module.named_parameters()})
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter.grad, parameters[name].grad, rtol=2e-5, atol=2e-6, msg=name)
    assert model.longcat_ngram.table.weight.grad.abs().sum() > 0
    restored = deepcopy(model)
    restored.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(forward(restored, seqs).loss, actual.loss)


def rms(value, weight=None, eps=1e-6):
    normalized = value * (value.square().mean(-1, keepdim=True) + eps).rsqrt()
    return normalized if weight is None else normalized * weight


def independent_reference(model, hidden, labels, total_valid, batch):
    """Direct tower equations: no NCP sequence, quantizer or loss helpers."""
    cfg = model.config
    token_mask = labels != -100
    concept_mask = token_mask.reshape(1, 4, 2).any(-1)
    positions = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]], dtype=hidden.dtype)
    balancing, zloss, counts = [], [], []

    def tower(value, index, pos, mask):
        layer = model.layers[str(index)]
        logits = F.linear(value.flatten(0, 1), layer.router.weight)
        probs = logits.softmax(-1)
        selected = probs.argmax(-1)[mask.flatten()]
        count = torch.bincount(selected, minlength=cfg.n_routed_experts)
        selected_probs = probs[mask.flatten()]
        n = selected.numel()
        balancing.append(
            cfg.n_routed_experts
            * (count * selected_probs.sum(0)).sum()
            / max(n * n, 1)
            * cfg.balancing_loss_cfg.balancing_loss_alpha
            / batch
        )
        zloss.append(
            logits[mask.flatten()].logsumexp(-1).square().sum() / max(n, 1) * cfg.z_loss_cfg.z_loss_alpha / batch
        )
        counts.append(count)
        return value + torch.tanh(F.linear(value, layer.proj.weight, layer.proj.bias) + 0.01 * pos.unsqueeze(-1))

    encoder = tower(hidden, 0, positions, token_mask)
    concepts = encoder.reshape(1, 4, 2, cfg.hidden_size).mean(2)
    teacher = torch.stack(
        [
            encoder[:, i : i + 2][:, token_mask[0, i : i + 2]].mean(1)
            if token_mask[0, i : i + 2].any()
            else encoder[:, i : i + 2].sum(1) * 0
            for i in range(0, 8, 2)
        ],
        dim=1,
    )
    vq_input = rms(teacher.detach(), eps=cfg.rms_norm_eps)
    targets = rms(teacher, eps=cfg.rms_norm_eps)
    vectors = []
    for index, book in enumerate(model.concept_quantizer.codebook):
        part = vq_input[..., index * 4 : (index + 1) * 4]
        distance = (part.unsqueeze(-2) - book).square().sum(-1)
        vectors.append(book[distance.argmin(-1)])
    quantized = torch.cat(vectors, -1)
    predicted_hidden = tower(concepts, 1, torch.tensor([[0.0, 1.0, 0.0, 1.0]]), concept_mask)
    decoded = []
    for head, book in zip(model.prediction_heads, model.concept_quantizer.codebook, strict=True):
        logits = F.linear(predicted_hidden, head.weight, head.bias)
        if cfg.concept_merge_mode == "softmax":
            logits = logits.softmax(-1)
        elif cfg.concept_merge_mode == "hard_top1":
            logits = F.one_hot(logits.argmax(-1), cfg.concept_codebook_size).to(logits)
        decoded.append(logits @ book)
    predicted = torch.cat(decoded, -1)
    expanded = []
    for doc in predicted.split(2, dim=1):
        repeated = doc.repeat_interleave(2, dim=1)
        if cfg.concept_shift_feature:
            repeated = torch.cat([torch.zeros_like(repeated[:, :1]), repeated[:, :-1]], 1)
        expanded.append(repeated)
    fusion = rms(
        encoder, model.decoder_fusion_encoder_norm.weight, cfg.rms_norm_eps
    ) + model.decoder_fusion_repeated_alpha * rms(
        torch.cat(expanded, 1), model.decoder_fusion_repeated_norm.weight, cfg.rms_norm_eps
    )
    decoder = tower(fusion, 2, positions, token_mask)
    logits = F.linear(rms(decoder, model.norm.weight, cfg.rms_norm_eps), model.lm_head.weight)
    ce = (
        F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="none", ignore_index=-100).sum()
        / total_valid
    )
    vq = (quantized - vq_input.detach()).square().mean(-1) + cfg.concept_commitment_cost * (
        quantized.detach() - vq_input
    ).square().mean(-1)
    vq = vq[concept_mask].sum() * 2 * cfg.concept_vq_loss_weight / total_valid
    target = targets[:, [1, 3]]
    if cfg.concept_detach_hlm_target:
        target = target.detach()
    hlm = (rms(predicted[:, [0, 2]], eps=cfg.rms_norm_eps) - target).square().mean(-1)
    hlm = hlm[concept_mask[:, [1, 3]]].sum() * 2 * cfg.concept_hlm_loss_weight / total_valid
    return ce + vq + hlm, sum(balancing), sum(zloss), torch.stack(counts), logits


@pytest.mark.parametrize("batch", [1, 2, 8])
@pytest.mark.parametrize("mode", ["raw_logits", "softmax", "hard_top1"])
@pytest.mark.parametrize("batch_towers", [False, True])
def test_ordinary_towers_match_independent_loss_and_all_gradients(model_factory, batch, mode, batch_towers):
    model = model_factory(concept_merge_mode=mode, concept_batch_towers=batch_towers)
    reference = deepcopy(model)
    inputs = [torch.randn(1, 8, 8, requires_grad=True) for _ in range(batch)]
    reference_inputs = [value.detach().clone().requires_grad_() for value in inputs]
    labels = [torch.tensor([[1, 2, 3, 4, 5, 6, 7, -100]]) for _ in inputs]
    for i, label in enumerate(labels):
        if i % 2:
            label[:, :2] = -100
        if i == 2:
            label[:] = -100
    total_valid = sum(int((label != -100).sum()) for label in labels)
    loss_contexts = contexts(model, labels)
    actual = model([sequence(value) for value in inputs], loss_contexts, return_router_logits=True)
    expected = [
        independent_reference(reference, value, label, total_valid, batch)
        for value, label in zip(reference_inputs, labels, strict=True)
    ]
    expected_loss = sum(item[0] for item in expected)
    expected_bal = sum(item[1] for item in expected)
    expected_z = sum(item[2] for item in expected)
    torch.testing.assert_close(actual.loss, expected_loss)
    torch.testing.assert_close(actual.balancing_loss, expected_bal)
    torch.testing.assert_close(actual.z_loss, expected_z)
    torch.testing.assert_close(actual.tokens_per_expert_global, sum(item[3] for item in expected))
    if actual.logits is not None:
        torch.testing.assert_close(actual.logits, torch.cat([item[4] for item in expected], 1).flatten(0, 1))
    (actual.loss + actual.balancing_loss).backward()
    (expected_loss + expected_bal + expected_z).backward()
    for actual_input, expected_input in zip(inputs, reference_inputs, strict=True):
        torch.testing.assert_close(actual_input.grad, expected_input.grad, atol=2e-6, rtol=2e-5)
    for (name, param), (other_name, other_param) in zip(
        model.named_parameters(), reference.named_parameters(), strict=True
    ):
        assert name == other_name
        if param.grad is None or other_param.grad is None:
            assert param.grad is None and other_param.grad is None, name
        else:
            torch.testing.assert_close(param.grad, other_param.grad, atol=2e-6, rtol=2e-5, msg=name)
    for field in (actual.router_logits, actual.router_weights, actual.extra_info):
        assert all(not value.requires_grad for value in field.values())


@pytest.mark.parametrize("pack_head", [False, True])
@pytest.mark.parametrize("with_vq", [False, True])
def test_main_stream_packed_towers_preserve_documents_and_gradients(
    model_factory: Callable[..., EagerNcp], pack_head: bool, with_vq: bool
) -> None:
    model = model_factory(
        gr_config=GRConfig(),
        concept_main_streams=True,
        concept_main_stream_vq=with_vq,
        concept_batch_towers=True,
        concept_pack_towers=True,
        concept_pack_lm_head=pack_head,
        lm_loss_cfg=CELossConfig(mode="chunk" if pack_head else "eager", chunk_size=3),
    )
    reference = deepcopy(model)
    reference.config.concept_pack_towers = False
    reference.config.concept_pack_lm_head = False
    head_lengths = []
    model.lm_head.register_forward_pre_hook(lambda module, args: head_lengths.append(args[0].shape[1]))
    lengths = {}
    for index, layer in model.layers.items():

        def capture(module, args, kwargs, key=index):
            lengths[key] = kwargs["seq_ctx"].cu_seq_lens_q.tolist()

        layer.register_forward_pre_hook(capture, with_kwargs=True)
    inputs = [torch.randn(1, 8, 8, requires_grad=True) for _ in range(2)]
    ref_inputs = [x.detach().clone().requires_grad_() for x in inputs]
    labels = [torch.tensor([[1, 2, 3, 4, 5, 6, 7, -100]]), torch.tensor([[1, -100, 3, 4, 5, 6, -100, -100]])]

    def forward(net, xs):
        losses = contexts(net, labels)
        for item in losses:
            item["z_loss"] = item["balancing"] = None
        return net([sequence(x) for x in xs], losses, return_router_logits=not pack_head)

    actual, expected = forward(model, inputs), forward(reference, ref_inputs)
    if with_vq:
        keys = ("ncp_lm_head_loss", "ncp_vq_loss", "ncp_hlm_loss")
        for key in keys:
            component = actual.extra_info[key].sum()
            assert component.item() > 0
            torch.testing.assert_close(component, expected.extra_info[key].sum())
        torch.testing.assert_close(actual.loss, sum(actual.extra_info[key].sum() for key in keys))
    assert head_lengths == ([16] if pack_head else [8, 8])
    assert lengths == {"0": [0, 4, 8, 12, 16], "1": [0, 2, 4, 6, 8], "2": [0, 4, 8, 12, 16]}
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    torch.testing.assert_close(actual.tokens_per_expert_global, expected.tokens_per_expert_global)
    actual.loss.backward()
    expected.loss.backward()
    for x, y in zip([*inputs, *model.parameters()], [*ref_inputs, *reference.parameters()], strict=True):
        torch.testing.assert_close(x.grad, y.grad, atol=2e-6, rtol=2e-5)


def test_gr_main_streams_read_chunk_write_and_document_shift(model_factory):
    model = model_factory(gr_config=GRConfig(), concept_main_streams=True, concept_main_stream_vq=False)
    tokens = torch.randn(1, 8, 8)
    state = model._prepare_sequence(sequence(tokens), None, False)
    main = torch.randn(1, 8, 4, 8, requires_grad=True)
    state.hidden_states = main
    model._prepare_concepts([state], batched=False)
    block = model.prediction_gr
    read, _ = block.read(main)
    torch.testing.assert_close(state.hidden_states, read.unflatten(1, (4, 2)).mean(2))
    normed = rms(main, block.norm + 1, block.eps)
    scales = 2 * torch.sigmoid(F.linear(normed.flatten(-2), block.write_gate.weight) / 4)
    scales = scales.unflatten(1, (4, 2)).mean(2)
    result = torch.randn_like(state.hidden_states, requires_grad=True)
    state.hidden_states = result
    model._prepare_decoder([state], batched=False)
    delta = scales.unsqueeze(-1) * result.unsqueeze(-2)
    expected = torch.zeros_like(main)
    for i in (0, 1):
        start = 4 * i
        expected[:, start + 1 : start + 4] = delta[:, 2 * i : 2 * i + 2].repeat_interleave(2, 1)[:, :3]
    torch.testing.assert_close(state.hidden_states, main + expected)
    assert not hasattr(model, "concept_quantizer") and not hasattr(model, "prediction_heads")
    state.hidden_states.sum().backward()
    assert result.grad is not None and block.write_gate.weight.grad is not None
    logits = model(sequence(tokens), None).logits
    assert torch.isfinite(logits).all()


class TestMainStreamVQ:
    def test_router_balancing_uses_each_towers_valid_positions(self, model_factory: Callable[..., EagerNcp]) -> None:
        model = model_factory(
            gr_config=GRConfig(),
            concept_main_streams=True,
            concept_main_stream_vq=True,
            lm_loss_cfg=CELossConfig(logits_z_loss_alpha=1e-5),
            balancing_loss_cfg=BalancingLossConfig(balancing_loss_alpha=0.001, balancing_loss_global_average=False),
        )
        labels = torch.tensor([[1, 2, 3, 4, 5, 6, -100, -100]])
        routed = []
        handles = [
            layer.register_forward_hook(lambda module, args, result: routed.append(result))
            for layer in model.layers.values()
        ]
        loss_ctx = contexts(model, [labels])[0]
        loss_ctx["z_loss"] = None
        output = model(sequence(torch.randn(1, 8, 8)), loss_ctx)
        for handle in handles:
            handle.remove()
        expected = torch.zeros(())
        valid_tokens = labels.flatten() != -100
        valid_concepts = valid_tokens.reshape(-1, model.config.concept_chunk_size).any(-1)
        for index, result in enumerate(routed):
            mask = valid_concepts if index in model.predictor_indices else valid_tokens
            probabilities = result["router_weights"][mask]
            assignments = result["router_topk_ids"][mask].flatten()
            counts = torch.bincount(assignments, minlength=model.config.n_routed_experts).float()
            expected = expected + model.config.n_routed_experts * (counts / counts.sum() * probabilities.mean(0)).sum()
        expected = expected * model.config.balancing_loss_cfg.balancing_loss_alpha
        torch.testing.assert_close(output.balancing_loss, expected)
        torch.testing.assert_close(output.tokens_per_expert_global.sum(-1), torch.tensor([6, 3, 6]))
        assert output.extra_info["reduced_logits_z_loss"].sum() > 0
        components = ("reduced_ce_loss", "reduced_logits_z_loss", "ncp_vq_loss", "ncp_hlm_loss")
        torch.testing.assert_close(output.loss, sum(output.extra_info[key].sum() for key in components))
        (output.loss + output.balancing_loss).backward()
        for layer in model.layers.values():
            gradient = layer.router.weight.grad
            assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0

    def test_rejects_legacy_topology_and_roundtrips_current_config(self) -> None:
        config = tiny_config(gr_config=GRConfig())
        restored = ConceptLMQwen35MoEGRConfig.model_validate_json(config.model_dump_json())
        assert restored == config and restored.uses_concept_vq
        saved = config.model_dump(round_trip=True)
        with pytest.raises(ValidationError, match="concept_main_streams"):
            ConceptLMQwen35MoEGRConfig.model_validate({**saved, "concept_main_streams": False})
        saved["model_type"] = "conceptlm_qwen35_moe"
        with pytest.raises(ValidationError, match="model_type"):
            ConceptLMQwen35MoEGRConfig.model_validate(saved)

    def test_shared_target_and_prediction_before_four_stream_write(
        self, model_factory: Callable[..., EagerNcp]
    ) -> None:
        # Use a different predictor pooling method to distinguish the teacher from the gated read.
        model = model_factory(
            gr_config=GRConfig(),
            concept_main_streams=True,
            concept_main_stream_vq=True,
            concept_chunk_merge_method="first",
        )
        labels = torch.tensor([[1, 2, 3, 4, 5, 6, -100, -100]])
        state = model._prepare_sequence(sequence(torch.randn(1, 8, 8)), contexts(model, [labels])[0], False)
        streams = torch.randn(1, 8, 4, 8, requires_grad=True)
        state.hidden_states = streams
        model._prepare_concepts([state], batched=False)

        target = rms(streams.detach().mean(-2).unflatten(1, (4, 2)).mean(2), eps=model.config.rms_norm_eps)
        target[:, -1] = 0  # Entirely ignored final chunk has a zero teacher.
        read, route = model.prediction_gr.read(streams)
        torch.testing.assert_close(state.hidden_states, read[:, ::2])
        torch.testing.assert_close(state.hlm_target, target)
        torch.testing.assert_close(state.vq_input, target)
        assert not state.hlm_target.requires_grad and not state.vq_input.requires_grad
        assert model.concept_hlm_target_norm.weight is model.concept_vq_pred_norm.weight is None
        books = model.concept_quantizer.codebook
        nearest = []
        for part, book in zip(target.chunk(len(books), dim=-1), books, strict=True):
            ids = (part.unsqueeze(-2) - book).square().sum(-1).argmin(-1)
            nearest.append(book[ids])
        quantized = torch.cat(nearest, dim=-1)
        torch.testing.assert_close(state.vq_vectors.transpose(0, 1), quantized)

        hidden = torch.randn_like(state.hidden_states, requires_grad=True)
        state.hidden_states = hidden
        model._prepare_decoder([state], batched=False)
        prediction = torch.cat(
            [head(hidden) @ book for head, book in zip(model.prediction_heads, books, strict=True)], dim=-1
        )
        torch.testing.assert_close(state.predicted, prediction)
        gates = route.scales.unflatten(1, (4, 2)).mean(2)
        delta = gates.unsqueeze(-1) * prediction.unsqueeze(-2)
        expanded = [torch.cat([torch.zeros_like(doc[:, :1]), doc[:, [0, 0, 1]]], dim=1) for doc in delta.split(2, 1)]
        torch.testing.assert_close(state.hidden_states, streams + torch.cat(expanded, dim=1))

        lm_loss = torch.zeros((), requires_grad=True)
        total, components = model._add_concept_losses([state], lm_loss, {})
        # Only the first document has a supervised successor. Three chunks are valid for VQ.
        token_scale = 2 / 6
        hlm = F.mse_loss(rms(prediction[:, 0], eps=model.config.rms_norm_eps), target[:, 1]) * token_scale
        valid_errors = (quantized[:, :3] - target[:, :3]).square().mean(-1)
        vq = valid_errors.sum() * (1 + model.config.concept_commitment_cost) * token_scale
        torch.testing.assert_close(components["ncp_hlm_loss"].sum(), hlm)
        torch.testing.assert_close(components["ncp_vq_loss"].sum(), vq)
        torch.testing.assert_close(total, lm_loss + vq + hlm)
        # Backpropagate both supervision and the decoder input to cover both uses of the prediction.
        (total + state.hidden_states.sum()).backward()
        for value in (
            hidden,
            streams,
            model.prediction_gr.write_gate.weight,
            model.prediction_heads[0].weight,
            *books,
        ):
            assert value.grad is not None and value.grad.abs().sum() > 0


class TestGRNormalization:
    @staticmethod
    def _read(branches: torch.Tensor, block: GatedResidualBlock) -> tuple[torch.Tensor, torch.Tensor | None]:
        normalized = rms(branches, eps=block.eps) * (1 + block.norm)
        flat = normalized.flatten(-2) / 4
        gates = F.linear(F.silu(F.linear(flat, block.down.weight)), block.up.weight).sigmoid()
        read = (gates.reshape_as(branches) * normalized).sum(-2) / 4
        scales = 2 * F.linear(flat, block.write_gate.weight).sigmoid() if block.write_gate is not None else None
        return read, scales

    def test_real_decoder_layers_use_one_norm_per_gr_read(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class Attention(nn.Module):
            def forward(self, hidden_states: torch.Tensor, **kwargs: object) -> dict[str, torch.Tensor]:
                return {"projected_output": hidden_states * 0.2}

        class Gate(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.router = SimpleNamespace()

            def forward(self, hidden_states: torch.Tensor, *args: object) -> dict[str, torch.Tensor]:
                return {"seen": hidden_states}

        monkeypatch.setattr(torch.cuda, "Stream", lambda *args, **kwargs: None)
        cfg = tiny_config(gr_config=GRConfig(checkpoint_route=False, checkpoint_write=False))
        model = cfg.build()
        layer = model.layers["0"]
        assert isinstance(layer, MoEDecoderLayer)
        assert isinstance(layer.input_layernorm, nn.Identity)
        assert isinstance(layer.post_attention_layernorm, nn.Identity)
        assert isinstance(model.norm, nn.Identity)
        concept = model.layers["1"]
        assert concept.attn_gr is concept.mlp_gr is None
        assert not isinstance(concept.input_layernorm, nn.Identity)
        assert not isinstance(concept.post_attention_layernorm, nn.Identity)
        assert model.concept_hlm_target_norm.weight is model.concept_vq_pred_norm.weight is None
        assert not any(name.startswith("decoder_fusion_") for name in model.state_dict())
        assert set(model.load_spec_mapping) == set(model.state_dict())

        layer.self_attn, layer.gate = Attention(), Gate()
        layer.n_shared_experts = 1
        reference = deepcopy(layer)
        x = (torch.randn(1, 8, 4, cfg.hidden_size) * 3).requires_grad_()
        y = x.detach().clone().requires_grad_()
        residual, routed, _, _, mlp_gr_context = layer._pre_moe_forward(
            x, sequence(x), (None, None), ForwardState.TRAINING, return_gr_context=True
        )
        assert mlp_gr_context is not None
        actual = layer._post_moe_forward(routed * 0.3, residual, routed * 0.4, mlp_gr_context=mlp_gr_context)
        read, scales = self._read(y, reference.attn_gr)
        assert scales is not None
        expected_residual = y + scales.unsqueeze(-1) * (read * 0.2).unsqueeze(-2)
        expected_read, scales = self._read(expected_residual, reference.mlp_gr)
        assert scales is not None
        expected = expected_residual + scales.unsqueeze(-1) * (
            (expected_read * 0.3 + expected_read * 0.4) * layer.hidden_factor
        ).unsqueeze(-2)
        torch.testing.assert_close(residual, expected_residual)
        torch.testing.assert_close(routed, expected_read)
        torch.testing.assert_close(actual, expected)
        actual.square().sum().backward()
        expected.square().sum().backward()
        torch.testing.assert_close(x.grad, y.grad, atol=2e-6, rtol=2e-5)
        for (name, param), (other_name, other) in zip(
            layer.named_parameters(), reference.named_parameters(), strict=True
        ):
            assert name == other_name
            torch.testing.assert_close(param.grad, other.grad, atol=2e-6, rtol=2e-5, msg=name)
        expected_final, _ = self._read(x.detach(), model.final_gr)
        torch.testing.assert_close(model._prepare_lm_hidden(x.detach()), expected_final)

    @pytest.mark.parametrize("merge", ["meanpooling", "first", "last", "conv", "csa"])
    def test_stage_boundary_uses_gr_write_without_norm_or_alpha(
        self, model_factory: Callable[..., EagerNcp], monkeypatch: pytest.MonkeyPatch, merge: str
    ) -> None:
        model = model_factory(gr_config=GRConfig(), concept_chunk_merge_method=merge)
        with torch.no_grad():
            for parameter in model.concept_chunk_merger.parameters():
                parameter.uniform_(-0.2, 0.2)
        assert not any(name.startswith("decoder_fusion_") for name, _ in model.named_parameters())
        assert model.init_extra_weights() == set()
        tokens = torch.randn(1, 8, 8)
        state = model._prepare_sequence(sequence(tokens), None, False)
        encoder = torch.randn_like(state.hidden_states, requires_grad=True)
        state.hidden_states = encoder
        model._prepare_concepts([state], batched=False)
        read, scales = self._read(encoder, model.prediction_gr)
        assert scales is not None
        chunked = model.concept_chunk_merger(read, [4, 4])[0]
        torch.testing.assert_close(state.hidden_states, chunked)
        target = rms(encoder.detach().mean(-2).unflatten(1, (4, 2)).mean(2), eps=model.config.rms_norm_eps)
        torch.testing.assert_close(state.vq_input, target)
        torch.testing.assert_close(state.hlm_target, target)
        assert state.concept_lengths == [2, 2]

        prediction_hidden = torch.randn_like(chunked, requires_grad=True)
        state.hidden_states = prediction_hidden
        write_calls = []
        original_write = model.prediction_gr.write

        def capture_write(branches: torch.Tensor, update: torch.Tensor, context: GRContext) -> torch.Tensor:
            write_calls.append((branches, update, context))
            return original_write(branches, update, context)

        monkeypatch.setattr(model.prediction_gr, "write", capture_write)
        model._prepare_decoder([state], batched=False)
        assert len(write_calls) == 1 and write_calls[0][0] is encoder
        decoded = torch.cat(
            [
                head(prediction_hidden) @ book
                for head, book in zip(model.prediction_heads, model.concept_quantizer.codebook, strict=True)
            ],
            dim=-1,
        )
        torch.testing.assert_close(state.predicted, decoded)
        delta = scales.unflatten(1, (4, 2)).mean(2).unsqueeze(-1) * decoded.unsqueeze(-2)
        expanded = torch.cat(
            [torch.cat((torch.zeros_like(doc[:, :1]), doc[:, [0, 0, 1]]), 1) for doc in delta.split(2, 1)], 1
        )
        torch.testing.assert_close(state.hidden_states, encoder + expanded)
        torch.testing.assert_close(state.hidden_states[:, [0, 4]], encoder[:, [0, 4]])
        targets = (
            encoder,
            prediction_hidden,
            *model.prediction_gr.parameters(),
            *model.prediction_heads.parameters(),
            *model.concept_quantizer.parameters(),
        )
        actual_grad = torch.autograd.grad(
            state.hidden_states.square().sum(), targets, retain_graph=True, allow_unused=True
        )
        expected_grad = torch.autograd.grad((encoder + expanded).square().sum(), targets, allow_unused=True)
        for actual, expected in zip(actual_grad, expected_grad, strict=True):
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


def test_topology_round_trip_and_registration():
    config = tiny_config(
        num_hidden_layers=12, concept_encoder_layers=3, concept_predictor_layers=6, concept_decoder_layers=3
    )
    restored = ConceptLMQwen35MoEConfig.model_validate_json(config.model_dump_json(round_trip=True))
    assert restored.model_dump(round_trip=True) == config.model_dump(round_trip=True)
    trainer_saved = ConceptLMQwen35MoEConfig.model_validate_json(config.model_dump_json())
    assert trainer_saved.model_dump(round_trip=True) == config.model_dump(round_trip=True)
    assert [i for i, kind in enumerate(restored.layers_type) if kind == "full_attention"] == [6]
    assert isinstance(restored.linear_attention, KDAConfig)
    assert isinstance(restored.lm_loss_cfg, CELossConfig)
    assert isinstance(get_model_config("conceptlm-qwen35-moe"), ConceptLMQwen35MoEConfig)
    assert get_model_config("conceptlm-qwen35-moe").compile_cfg is False
    assert ncp_depths(13) == (3, 7, 3)


@pytest.mark.parametrize(
    "update,match",
    [
        ({"concept_encoder_layers": 0}, "greater than 0"),
        ({"concept_decoder_layers": 2}, "tower depths"),
        ({"concept_num_codebooks": 0}, "greater than 0"),
        ({"concept_num_codebooks": 3}, "divisible"),
        ({"concept_main_streams": False, "concept_main_stream_vq": True}, "concept_main_streams"),
        (
            {
                "gr_config": GRConfig(),
                "concept_main_streams": True,
                "concept_main_stream_vq": True,
                "concept_num_codebooks": 3,
            },
            "divisible",
        ),
        ({"concept_chunk_size": 0}, "greater than 0"),
        ({"concept_chunk_merge_method": "unsupported"}, "Input should be"),
        ({"ep_size": 2}, "ep_size"),
        ({"gr_config": GRConfig(), "first_k_dense_replace": 1}, "all-MoE"),
        ({"gr_config": GRConfig(checkpoint_cache_scales=True)}, "cached read contexts"),
        ({"mtp_config": MTPConfig(num_layers=1)}, "does not support MTP"),
        ({"generate_config": GenerateConfig()}, "does not support generation"),
        ({"expert_tp_size": 2}, "expert_tp_size"),
        ({"compile_cfg": None}, "Input should be"),
        ({"compile_cfg": True}, "Input should be"),
        ({"compile_cfg": {}}, "Input should be"),
        ({"lm_loss_cfg": CELossConfig(loss_reduction="sample")}, "token loss reduction"),
        ({"lm_loss_cfg": CELossConfig(loss_reduction="square")}, "token loss reduction"),
    ],
)
def test_unsupported_config_rejected(update, match):
    with pytest.raises(ValidationError, match=match):
        tiny_config(**update)


def test_model_guards_reject_before_runtime_or_io(model_factory, tmp_path, monkeypatch):
    model = model_factory()
    for method in (
        model.from_hf,
        model.set_hf,
        model.save_hf,
        model.async_save_hf,
        model.config.from_hf,
        model.config.save_hf,
    ):
        with pytest.raises(NotImplementedError, match="HuggingFace"):
            method(tmp_path / "must-not-be-created")
    assert not (tmp_path / "must-not-be-created").exists()
    with pytest.raises(NotImplementedError, match="generation"):
        model.generate()
    monkeypatch.setattr(MoE, "fully_shard", lambda *args, **kwargs: pytest.fail("guard must run first"))
    with pytest.raises(ValueError, match="parallel size 1"):
        model.fully_shard(FSDPConfig(tp_size=2))
    with pytest.raises(ValueError, match="parallel size 1"):
        model.fully_shard(FSDPConfig(ep_size=2))
    with pytest.raises(ValueError, match="eager execution"):
        model.fully_shard(FSDPConfig(torch_compile=True))
    context = sequence(torch.randn(1, 8, 8))
    context.sequence_parallel_mesh = SimpleNamespace(size=lambda: 2)
    with pytest.raises(ValueError, match="sequence parallel size 1"):
        model(context, None)
    loss = contexts(model, [torch.ones(1, 8, dtype=torch.long)])[0]
    loss["lm"].loss_cfg = CELossConfig(loss_reduction="sample")
    with pytest.raises(ValueError, match="token loss reduction"):
        model(sequence(torch.randn(1, 8, 8)), loss)


@pytest.mark.parametrize(
    "merge_method,csa_overlap", [("meanpooling", True), ("conv", True), ("csa", True), ("csa", False)]
)
def test_initialization_covers_every_parameter_and_preserves_checkpoint_keys(model_factory, merge_method, csa_overlap):
    model = model_factory(concept_chunk_merge_method=merge_method, concept_csa_overlap=csa_overlap)
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(float("nan"))
    model.init_weights()
    assert all(torch.isfinite(param).all() for param in model.parameters())
    torch.testing.assert_close(model.decoder_fusion_repeated_alpha, torch.ones(1))
    assert set(model.load_spec_mapping) == set(model.state_dict())
    assert {f"concept_quantizer.codebook.{i}" for i in range(2)} <= set(model.state_dict())
    restored_config = ConceptLMQwen35MoEConfig.model_validate_json(model.config.model_dump_json())
    assert restored_config.concept_chunk_merge_method == merge_method
    assert restored_config.concept_csa_overlap is csa_overlap
    assert model.concept_chunk_merger.csa_overlap is csa_overlap
    for parameter in model.concept_chunk_merger.parameters():
        torch.testing.assert_close(parameter, torch.zeros_like(parameter))
        with torch.no_grad():
            parameter.uniform_(-0.1, 0.1)
    restored = EagerNcp(restored_config)
    restored.load_state_dict(model.state_dict(), strict=True)
    for key, value in restored.state_dict().items():
        torch.testing.assert_close(value, model.state_dict()[key])


@pytest.mark.parametrize(
    "merge_method,csa_overlap", [("meanpooling", True), ("conv", True), ("csa", True), ("csa", False)]
)
def test_inherited_sharding_owns_concept_parameters_once_at_root(
    model_factory, monkeypatch, merge_method, csa_overlap
):
    model = model_factory(concept_chunk_merge_method=merge_method, concept_csa_overlap=csa_overlap)
    fsdp_mesh = SimpleNamespace(size=lambda: 1)
    hsdp_mesh = SimpleNamespace(size=lambda: 1)

    def init_mesh(config):
        model.fsdp_mesh = fsdp_mesh
        model.hsdp_mesh = hsdp_mesh
        model.ep_mesh = fsdp_mesh

    monkeypatch.setattr(model, "_init_device_mesh", init_mesh)
    monkeypatch.setattr(model, "_to_empty_meta", lambda: None)
    monkeypatch.setattr(nn.Module, "set_modules_to_forward_prefetch", lambda *args: None, raising=False)
    calls = []

    def record_shard(**kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(model, "_fully_shard", record_shard)
    model.fully_shard(FSDPConfig(recompute_ratio=0, cpu_offload=True, hsdp_sharding_size=1, torch_compile=False))
    root_calls = [call for call in calls if call.get("module") is None]
    assert len(root_calls) == 1
    assert all(call["mesh"] is hsdp_mesh for call in calls)
    assert all(call["offload_policy"] is not None for call in calls)
    child_owned = {
        id(param) for call in calls if call.get("module") is not None for param in call["module"].parameters()
    }
    root_owned = {name for name, param in model.named_parameters() if id(param) not in child_owned}
    expected = {
        name
        for name, _ in model.named_parameters()
        if name.startswith(("concept_quantizer.", "concept_chunk_merger.", "prediction_heads.", "decoder_fusion_"))
    }
    assert root_owned == expected
    assert set(model.load_spec_mapping) == set(model.state_dict())


def test_single_sequence_matches_list_and_inference_keeps_packed_logits(model_factory):
    model = model_factory()
    other = deepcopy(model)
    hidden = torch.randn(1, 8, 8)
    labels = [torch.tensor([[1, 2, 3, 4, 5, 6, 7, -100]])]
    single = model(sequence(hidden), contexts(model, labels)[0])
    grouped = other([sequence(hidden)], contexts(other, labels))
    for name in ("loss", "balancing_loss", "z_loss", "tokens_per_expert_global", "logits"):
        torch.testing.assert_close(single[name], grouped[name])
    inference = model(sequence(hidden), None)
    assert inference.loss is None
    assert inference.logits.shape == (1, 8, 13)


def test_default_initializer_tracks_root_and_child_hook_names():
    from xtuner.v1.utils.init_weight import default_init_weights

    class HookModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.full((2,), float("nan")))

        def init_extra_weights(self):
            with torch.no_grad():
                self.scale.fill_(3)
            return {"scale"}

    model = HookModule()
    model.child = HookModule()
    assert default_init_weights(model) == {"scale", "child.scale"}
    assert torch.all(model.scale == 3)
    assert torch.all(model.child.scale == 3)


@pytest.mark.parametrize(("dtype", "eps"), [(torch.float32, 0.0), (torch.float16, 1e-8)])
def test_missing_adamw_state_initialization_preserves_first_real_update(dtype, eps, monkeypatch):
    from unittest.mock import Mock

    from xtuner.v1.engine.train_engine import TrainEngine

    used = nn.Parameter(torch.tensor([1.0], dtype=dtype))
    unused = nn.Parameter(torch.tensor([2.0], dtype=dtype))
    optimizer = torch.optim.AdamW([used, unused], lr=0.01, weight_decay=0.1, eps=eps, foreach=False, fused=False)
    used.grad = torch.tensor([0.5], dtype=dtype)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    used_state = {key: value.clone() for key, value in optimizer.state[used].items()}
    used_before = used.detach().clone()
    unused_before = unused.detach().clone()
    used.grad = torch.tensor([0.25], dtype=dtype)
    gradient = used.grad
    step = Mock(wraps=optimizer.step)
    monkeypatch.setattr(optimizer, "step", step)

    engine = object.__new__(TrainEngine)
    engine.optimizer = optimizer
    engine._initialize_missing_adamw_state()

    assert step.call_count == 0
    assert used.grad is gradient
    assert optimizer.state[unused].keys() == {"step", "exp_avg", "exp_avg_sq"}
    assert optimizer.state[unused]["step"].item() == 0
    assert torch.count_nonzero(optimizer.state[unused]["exp_avg"]) == 0
    assert torch.count_nonzero(optimizer.state[unused]["exp_avg_sq"]) == 0
    for key, value in optimizer.state[used].items():
        torch.testing.assert_close(value, used_state[key])
    torch.testing.assert_close(used, used_before)
    torch.testing.assert_close(unused, unused_before)
    torch.testing.assert_close(used.grad, torch.tensor([0.25], dtype=dtype))
    assert unused.grad is None
    assert [group["lr"] for group in optimizer.param_groups] == [0.01]

    used.grad = None
    unused.grad = torch.tensor([0.5], dtype=dtype)
    optimizer.step()
    assert step.call_count == 1
    expected = nn.Parameter(unused_before)
    expected_optimizer = torch.optim.AdamW([expected], lr=0.01, weight_decay=0.1, eps=eps, foreach=False, fused=False)
    expected.grad = torch.tensor([0.5], dtype=dtype)
    expected_optimizer.step()
    torch.testing.assert_close(unused, expected, rtol=0, atol=0)
    for key in ("step", "exp_avg", "exp_avg_sq"):
        torch.testing.assert_close(
            optimizer.state[unused][key], expected_optimizer.state[expected][key], rtol=0, atol=0
        )


def _fsdp_dcp_worker(rank, rendezvous, checkpoint_dir, hsdp, world_size):
    from contextlib import nullcontext
    from datetime import timedelta

    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import set_model_state_dict, set_optimizer_state_dict
    from torch.distributed.tensor import DTensor, Shard

    import xtuner.v1.engine.train_engine as engine_module
    from xtuner.v1.engine.train_engine import TrainEngine

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", init_method=rendezvous, rank=rank, world_size=world_size, timeout=timedelta(seconds=300)
    )
    engine_module.profile_time_and_memory = lambda _: nullcontext()
    try:
        fsdp_config = FSDPConfig(
            param_dtype=torch.float32,
            reduce_dtype=torch.float32,
            recompute_ratio=0,
            torch_compile=False,
            hsdp_sharding_size=world_size // 2 if hsdp else None,
        )
        config = tiny_config()

        def build(config):
            # FSDP2 does not synchronize independently initialized HSDP replicas.
            torch.manual_seed(123)
            model = EagerNcp(config).cuda()
            model.fully_shard(fsdp_config)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
            engine = object.__new__(TrainEngine)
            engine.model, engine.optimizer, engine.model_cfg = model, optimizer, config
            return engine

        source = build(config)

        def update(engine, step):
            torch.manual_seed(17 + step + rank)
            hidden = [torch.randn(1, 8, 8, device="cuda") for _ in range(2)]
            labels = [torch.tensor([[1, 2, 3, 4, 5, 6, 7, -100]], device="cuda") for _ in hidden]
            labels[rank % len(labels)][:, :2] = -100
            output = engine.model([sequence(value) for value in hidden], contexts(engine.model, labels))
            (output.loss + output.balancing_loss).backward()
            managed = {
                name: param.grad.to_local().clone()
                for name, param in engine.model.named_parameters()
                if param.grad is not None and any(isinstance(place, Shard) for place in param.placements)
            }
            engine.model.scale_and_reduce_grad()
            for name, param in engine.model.named_parameters():
                assert isinstance(param, DTensor), name
                if name in managed:
                    torch.testing.assert_close(param.grad.to_local(), managed[name], rtol=0, atol=0)
            for book in engine.model.concept_quantizer.codebook:
                assert book.grad is not None and torch.isfinite(book.grad.to_local()).all()
            engine.optimizer.step()
            engine.optimizer.zero_grad(set_to_none=True)
            return output.loss.detach()

        update(source, 0)
        dcp.save(source._get_dcp_state_dict(cpu_offload=False), checkpoint_id=checkpoint_dir)
        restored_config = ConceptLMQwen35MoEConfig.model_validate_json(config.model_dump_json(round_trip=True))
        restored = build(restored_config)
        destinations = restored._get_dcp_state_dict(cpu_offload=False)
        dcp.load(destinations, checkpoint_id=checkpoint_dir)
        set_model_state_dict(restored.model, destinations["model"])
        set_optimizer_state_dict(restored.model, restored.optimizer, destinations["optimizer"])
        torch.testing.assert_close(update(source, 1), update(restored, 1), rtol=0, atol=0)
        for (name, param), (other_name, other) in zip(
            source.model.named_parameters(), restored.model.named_parameters(), strict=True
        ):
            assert name == other_name
            torch.testing.assert_close(param.to_local(), other.to_local(), rtol=0, atol=0)
            for key, value in source.optimizer.state[param].items():
                other_value = restored.optimizer.state[other][key]
                if isinstance(value, torch.Tensor):
                    local = value.to_local() if isinstance(value, DTensor) else value
                    other_local = other_value.to_local() if isinstance(other_value, DTensor) else other_value
                    torch.testing.assert_close(local, other_local, rtol=0, atol=0)
                    if key in ("exp_avg", "exp_avg_sq"):
                        assert value.dtype == torch.float32
                else:
                    assert value == other_value
    finally:
        dist.destroy_process_group()


NCP_TEST_WORLD_SIZE = int(os.environ.get("NCP_TEST_WORLD_SIZE", "2"))


@pytest.mark.skipif(
    torch.cuda.device_count() < NCP_TEST_WORLD_SIZE, reason="NCP_TEST_WORLD_SIZE CUDA GPUs are required"
)
@pytest.mark.parametrize("hsdp", [False, True])
def test_real_fsdp_dcp_resume_next_update(tmp_path, hsdp):
    assert NCP_TEST_WORLD_SIZE >= 2 and NCP_TEST_WORLD_SIZE % 2 == 0
    torch.multiprocessing.spawn(
        _fsdp_dcp_worker,
        args=((tmp_path / "rendezvous").as_uri(), str(tmp_path / "checkpoint"), hsdp, NCP_TEST_WORLD_SIZE),
        nprocs=NCP_TEST_WORLD_SIZE,
        join=True,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for the real KDA/MoE kernels")
@pytest.mark.parametrize(
    "gr,main_stream_vq",
    [(False, False), (True, False), (True, True)],
    ids=["single", "main-stream-ce", "main-stream-vq"],
)
def test_real_kda_moe_forward_backward(gr: bool, main_stream_vq: bool) -> None:
    torch.manual_seed(19)
    config = tiny_config(
        gr_config=GRConfig() if gr else None,
        concept_main_streams=gr,
        concept_main_stream_vq=main_stream_vq,
        hidden_size=128,
        concept_num_codebooks=4,
        concept_codebook_size=16,
        moe_intermediate_size=64,
        attention=MHAConfig(num_attention_heads=2, num_key_value_heads=1, head_dim=64),
        linear_attention=KDAConfig(num_heads=2, head_dim=64),
    )
    from xtuner.v1.module.attention.kda import KimiDeltaAttention

    # Match the supported 16-bit expert-kernel storage while retaining FP32 decay parameters.
    model = config.build().cuda().bfloat16()
    for module in model.modules():
        if isinstance(module, KimiDeltaAttention):
            module.A_log.data = module.A_log.data.float()
            module.dt_bias.data = module.dt_bias.data.float()
    model.init_weights()
    ids = torch.randint(0, config.vocab_size, (1, 17), device="cuda")
    seq_ctx = SequenceContext.from_input_ids((ids[:, :-1],), device="cuda")
    lm = config.lm_loss_cfg.build({"shifted_labels": ids[:, 1:]})
    lm = LMHeadLossContext.build_batches([lm])[0]
    output = model(
        seq_ctx, dict(lm=lm, balancing=config.balancing_loss_cfg.build(), z_loss=config.z_loss_cfg.build(), mtp=None)
    )
    assert torch.isfinite(output.loss)
    (output.loss + output.balancing_loss).backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
    assert output.tokens_per_expert_global.sum(-1).tolist() == [16, 8, 16]


def _real_kda_engine_worker(rank, rendezvous, world_size, batch_towers=False, sonic=False):
    from datetime import timedelta

    import torch.distributed as dist
    from torch.distributed.tensor import DTensor

    from xtuner.v1.engine.train_engine import TrainEngine

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", init_method=rendezvous, rank=rank, world_size=world_size, timeout=timedelta(seconds=600)
    )
    try:
        torch.manual_seed(31)
        config = tiny_config(
            concept_batch_towers=batch_towers,
            concept_fuse_prediction_heads=batch_towers,
            expert_backend="sonicmoe" if sonic else "grouped_gemm",
            sonicmoe_cfg=SonicMoEBackendConfig(merge_micro_batches=sonic),
            hidden_size=128,
            concept_num_codebooks=4,
            concept_codebook_size=16,
            moe_intermediate_size=128 if sonic else 64,
            attention=MHAConfig(num_attention_heads=2, num_key_value_heads=1, head_dim=64),
            linear_attention=KDAConfig(num_heads=2, head_dim=64),
            balancing_loss_cfg=BalancingLossConfig(balancing_loss_alpha=0.03, balancing_loss_global_average=True),
            z_loss_cfg=ZLossConfig(z_loss_alpha=0.02, z_loss_global_average=True),
        )

        def build_engines():
            torch.manual_seed(31)
            engine = TrainEngine(
                config,
                AdamWConfig(lr=0.003, weight_decay=0.01),
                FSDPConfig(
                    param_dtype=torch.bfloat16,
                    reduce_dtype=torch.float32,
                    recompute_ratio=0,
                    torch_compile=False,
                ),
            )
            engine.init_model_weights()
            reference = None
            if sonic:
                reference_config = config.model_copy(deep=True)
                reference_config.concept_batch_towers = False
                reference_config.concept_fuse_prediction_heads = False
                reference_config.sonicmoe_cfg.merge_micro_batches = False
                reference = TrainEngine(
                    reference_config, AdamWConfig(lr=0.003, weight_decay=0.01), engine.fsdp_cfg.model_copy(deep=True)
                )
                reference.init_model_weights()
                with torch.no_grad():
                    for (name, parameter), (other_name, other) in zip(
                        engine.model.named_parameters(), reference.model.named_parameters(), strict=True
                    ):
                        assert name == other_name
                        other.to_local().copy_(parameter.to_local())
            return engine, reference

        engine, reference = build_engines()
        for micro_batch in (1, 2, 8):
            if sonic:
                engine, reference = build_engines()
            engine.intra_layer_micro_batch = micro_batch
            for step in range(2):
                torch.manual_seed(37 + rank + step)
                ids = [torch.randint(0, config.vocab_size, (1, 17), device="cuda") for _ in range(micro_batch)]
                labels = [item[:, 1:].clone() for item in ids]
                labels[0][:, : rank % 4] = -100
                if micro_batch == 8:
                    labels[-1].fill_(-100)

                def batches_for(model):
                    return [
                        {
                            "seq_ctx": SequenceContext.from_input_ids((item[:, :-1],), device="cuda"),
                            "loss_ctx": loss,
                        }
                        for item, loss in zip(ids, contexts(model, labels), strict=True)
                    ]

                batches = batches_for(engine.model)
                before = engine.model.concept_quantizer.codebook[0].to_local().detach().clone()
                result = engine.train_step(batches)
                assert math.isfinite(result["total_loss"])
                if reference is not None:
                    reference.intra_layer_micro_batch = micro_batch
                    expected = reference.train_step(batches_for(reference.model))
                    torch.testing.assert_close(result["total_loss"], expected["total_loss"], rtol=0.04, atol=0.004)
                    assert result["logs_info"].keys() == expected["logs_info"].keys()
                    for name, value in result["logs_info"].items():
                        torch.testing.assert_close(value, expected["logs_info"][name], rtol=0.04, atol=0.004, msg=name)
                    for (name, parameter), (other_name, other) in zip(
                        engine.model.named_parameters(), reference.model.named_parameters(), strict=True
                    ):
                        assert name == other_name
                        assert parameter.grad is not None and other.grad is not None, name
                        if name.startswith("prediction_heads."):
                            tolerance = dict(rtol=0.25, atol=0.04)
                        elif name == "embed_tokens.weight":
                            tolerance = dict(rtol=0.04, atol=0.015)
                        elif name == "lm_head.weight":
                            tolerance = dict(rtol=0.04, atol=0.008)
                        else:
                            tolerance = dict(rtol=0.04, atol=0.006)
                        torch.testing.assert_close(
                            parameter.grad.to_local(),
                            other.grad.to_local(),
                            **tolerance,
                            msg=lambda message, name=name: f"{name}\n{message}",
                        )
                for name, param in engine.model.named_parameters():
                    assert isinstance(param, DTensor), name
                    assert param.grad is not None, name
                    assert torch.isfinite(param.grad.to_local()).all(), name
                grad_norm = engine.clip_grad_norm()
                assert torch.isfinite(grad_norm)
                engine.step_optimizer(grad_norm)
                if reference is not None:
                    expected_norm = reference.clip_grad_norm()
                    torch.testing.assert_close(grad_norm, expected_norm, rtol=0.04, atol=0.004)
                    reference.step_optimizer(expected_norm)
                    # Merged expert GEMMs change BF16 accumulation order, and AdamW
                    # amplifies those differences into lr-sized update deltas.
                    for (name, parameter), (_, other) in zip(
                        engine.model.named_parameters(), reference.model.named_parameters(), strict=True
                    ):
                        torch.testing.assert_close(
                            parameter.to_local(),
                            other.to_local(),
                            rtol=0.1,
                            atol=0.02,
                            msg=lambda message, name=name: f"{name}\n{message}",
                        )
                after = engine.model.concept_quantizer.codebook[0].to_local().detach()
                changed = torch.tensor(not torch.equal(before, after), device="cuda", dtype=torch.int32)
                dist.all_reduce(changed)
                assert changed.item() > 0, "The real optimizer step must update the codebook"
                print(f"NCP real KDA/MoE engine rank={rank} MBS={micro_batch} step={step} loss={result['total_loss']}")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    torch.cuda.device_count() < NCP_TEST_WORLD_SIZE, reason="NCP_TEST_WORLD_SIZE CUDA GPUs are required"
)
def test_real_kda_moe_distributed_engine(tmp_path):
    """Use production attention, experts, sharding and engine on every rank."""
    assert NCP_TEST_WORLD_SIZE >= 2
    torch.multiprocessing.spawn(
        _real_kda_engine_worker,
        args=((tmp_path / "real-kda-rendezvous").as_uri(), NCP_TEST_WORLD_SIZE),
        nprocs=NCP_TEST_WORLD_SIZE,
        join=True,
    )


def _real_hybrid_muon_dcp_worker(rank, rendezvous, checkpoint_dir, world_size, merge_method="meanpooling"):
    from datetime import timedelta
    from pathlib import Path

    import torch.distributed as dist
    from torch.distributed.tensor import DTensor

    from xtuner.v1.engine.train_engine import TrainEngine

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", init_method=rendezvous, rank=rank, world_size=world_size, timeout=timedelta(seconds=600)
    )
    try:
        config = tiny_config(
            concept_chunk_merge_method=merge_method,
            num_hidden_layers=12,
            concept_encoder_layers=4,
            concept_predictor_layers=4,
            concept_decoder_layers=4,
            hidden_size=128,
            concept_num_codebooks=4,
            concept_codebook_size=16,
            moe_intermediate_size=64,
            n_routed_experts=8,
            attention=MHAConfig(num_attention_heads=2, num_key_value_heads=1, head_dim=64),
            linear_attention=KDAConfig(num_heads=2, head_dim=64),
            balancing_loss_cfg=BalancingLossConfig(balancing_loss_alpha=0.03, balancing_loss_global_average=True),
            z_loss_cfg=ZLossConfig(z_loss_alpha=0.02, z_loss_global_average=True),
        )
        assert config.layers_type == (["linear_attention"] * 3 + ["full_attention"]) * 3
        optim_config = MuonConfig(
            lr=0.003,
            weight_decay=0.1,
            one_d_weight_decay=0.0,
            embedding_weight_decay=0.0,
            lm_head_weight_decay=0.0,
            param_overrides={
                r"(?:^|\.)concept_quantizer\.codebook\.\d+$": {"algorithm": "adamw", "weight_decay": 0.0}
            },
        )
        fsdp_config = FSDPConfig(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            recompute_ratio=0,
            torch_compile=False,
        )

        def build(model_config, optimizer_config):
            torch.manual_seed(43)
            engine = TrainEngine(model_config, optimizer_config, fsdp_config)
            engine.init_model_weights()
            codebooks = set(engine.model.concept_quantizer.codebook)
            muon_groups = [group for group in engine.optimizer.param_groups if group["algorithm"] == "muon"]
            assert muon_groups
            for group in engine.optimizer.param_groups:
                if codebooks.intersection(group["params"]):
                    assert group["algorithm"] == "adamw" and group["weight_decay"] == 0.0
            return engine

        def update(engine, micro_batch, step):
            engine.intra_layer_micro_batch = micro_batch
            torch.manual_seed(47 + rank + step)
            ids = [torch.randint(0, config.vocab_size, (1, 17), device="cuda") for _ in range(micro_batch)]
            labels = [item[:, 1:].clone() for item in ids]
            labels[0][:, : rank % 4] = -100
            losses = contexts(engine.model, labels)
            batches = [
                {"seq_ctx": SequenceContext.from_input_ids((item[:, :-1],), device="cuda"), "loss_ctx": loss}
                for item, loss in zip(ids, losses, strict=True)
            ]
            merger_parameters = dict(engine.model.concept_chunk_merger.named_parameters())
            before_merger = {
                name: parameter.to_local().detach().clone() for name, parameter in merger_parameters.items()
            }
            assert bool(merger_parameters) == (merge_method in ("conv", "csa"))
            result = engine.train_step(batches)
            assert math.isfinite(result["total_loss"])
            for name, param in engine.model.named_parameters():
                assert isinstance(param, DTensor), name
                assert param.grad is not None and torch.isfinite(param.grad.to_local()).all(), name
            norm = engine.clip_grad_norm()
            assert torch.isfinite(norm)
            engine.step_optimizer(norm)
            if merger_parameters:
                # Learned merger tensors must participate in the optimizer and change,
                # not merely survive the generic model/state equality checks below.
                changed = torch.tensor(
                    any(
                        not torch.equal(before_merger[name], parameter.to_local())
                        for name, parameter in merger_parameters.items()
                    ),
                    device="cuda",
                    dtype=torch.int32,
                )
                dist.all_reduce(changed)
                assert changed.item() > 0, f"{merge_method} merger must receive a real optimizer update"
                for name, parameter in merger_parameters.items():
                    assert engine.optimizer.state[parameter], name
            return result["total_loss"]

        def assert_equal(source, restored):
            source_names = {param: name for name, param in source.model.named_parameters()}
            restored_names = {param: name for name, param in restored.model.named_parameters()}
            for source_group, restored_group in zip(
                source.optimizer.param_groups, restored.optimizer.param_groups, strict=True
            ):
                assert source_group.keys() == restored_group.keys()
                for key, value in source_group.items():
                    if key == "params":
                        assert [source_names[param] for param in value] == [
                            restored_names[param] for param in restored_group[key]
                        ]
                    else:
                        assert value == restored_group[key], key
            for (name, param), (other_name, other) in zip(
                source.model.named_parameters(), restored.model.named_parameters(), strict=True
            ):
                assert name == other_name
                torch.testing.assert_close(param.to_local(), other.to_local(), rtol=0, atol=0)
                source_state = source.optimizer.state[param]
                restored_state = restored.optimizer.state[other]
                assert source_state.keys() == restored_state.keys(), name
                for key, value in source_state.items():
                    other_value = restored_state[key]
                    if isinstance(value, torch.Tensor):
                        local = value.to_local() if isinstance(value, DTensor) else value
                        other_local = other_value.to_local() if isinstance(other_value, DTensor) else other_value
                        torch.testing.assert_close(local, other_local, rtol=0, atol=0)
                        if key in ("momentum", "variance"):
                            assert value.dtype == torch.float32, (name, key)
                    else:
                        assert value == other_value, (name, key)

        source = build(config, optim_config)
        update(source, micro_batch=1, step=0)
        source.save_dcp(Path(checkpoint_dir))
        restored_config = ConceptLMQwen35MoEConfig.model_validate_json(config.model_dump_json())
        assert restored_config.concept_chunk_merge_method == merge_method
        restored_optimizer_config = MuonConfig.model_validate_json(optim_config.model_dump_json())
        restored = build(restored_config, restored_optimizer_config)
        restored.load_dcp(Path(checkpoint_dir))
        assert_equal(source, restored)
        assert update(source, micro_batch=2, step=1) == update(restored, micro_batch=2, step=1)
        assert_equal(source, restored)
        print(f"NCP hybrid KDA/MHA Muon DCP rank={rank} merge={merge_method}: state and next update match exactly")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    torch.cuda.device_count() < NCP_TEST_WORLD_SIZE, reason="NCP_TEST_WORLD_SIZE CUDA GPUs are required"
)
def test_real_hybrid_muon_dcp_resume_next_update(tmp_path, monkeypatch):
    """Qualify the production hybrid towers, portable optimizer and DCP on all
    ranks."""
    assert NCP_TEST_WORLD_SIZE >= 2
    monkeypatch.setenv("XTUNER_DETERMINISTIC", "true")
    torch.multiprocessing.spawn(
        _real_hybrid_muon_dcp_worker,
        args=((tmp_path / "hybrid-rendezvous").as_uri(), str(tmp_path / "hybrid-checkpoint"), NCP_TEST_WORLD_SIZE),
        nprocs=NCP_TEST_WORLD_SIZE,
        join=True,
    )


@pytest.mark.parametrize("count", [1, 2, 8])
@pytest.mark.parametrize("merge_mode", ["raw_logits", "softmax", "hard_top1"])
def test_fused_prediction_heads_preserve_model_objective_and_all_gradients(model_factory, count, merge_mode):
    reference = model_factory(concept_merge_mode=merge_mode)
    fused = deepcopy(reference)
    fused.config.concept_fuse_prediction_heads = True
    assert set(reference.state_dict()) == set(fused.state_dict())
    labels = [torch.tensor([[1, 2, -100, 4, 5, 6, 7, -100]]) for _ in range(count)]
    if count > 1:
        labels[-1].fill_(-100)
    inputs = [torch.randn(1, 8, 8, requires_grad=True) for _ in range(count)]
    other_inputs = [value.detach().clone().requires_grad_() for value in inputs]
    a = reference([sequence(value) for value in inputs], contexts(reference, labels))
    b = fused([sequence(value) for value in other_inputs], contexts(fused, labels))
    for key in ("loss", "balancing_loss", "z_loss", "logits", "tokens_per_expert_global"):
        torch.testing.assert_close(a[key], b[key], rtol=2e-5, atol=2e-6)
    (a.loss + a.balancing_loss).backward()
    (b.loss + b.balancing_loss).backward()
    for value, other in zip(inputs, other_inputs, strict=True):
        torch.testing.assert_close(value.grad, other.grad, rtol=3e-5, atol=2e-6)
    for (name, value), (other_name, other) in zip(reference.named_parameters(), fused.named_parameters(), strict=True):
        assert name == other_name
        if value.grad is None:
            assert other.grad is None, name
        else:
            torch.testing.assert_close(value.grad, other.grad, rtol=3e-5, atol=2e-6, msg=name)


def test_fused_prediction_heads_keep_custom_and_hooked_forward_calls(model_factory):
    model = model_factory(concept_fuse_prediction_heads=True)
    calls = []

    class CustomLinear(nn.Linear):
        def forward(self, value):
            calls.append("custom")
            return super().forward(value) + 0.125

    model.prediction_heads[0] = CustomLinear(8, 4)
    value = torch.randn(1, 4, 8)
    expected = torch.stack([head(value) for head in model.prediction_heads], dim=2)
    calls.clear()
    torch.testing.assert_close(model._prediction_logits(value), expected)
    assert calls == ["custom"]
    model.prediction_heads[0] = nn.Linear(8, 4)
    handle = model.prediction_heads[0].register_forward_hook(lambda *args: calls.append("hook"))
    calls.clear()
    model._prediction_logits(value)
    assert calls == ["hook"]
    handle.remove()


def test_fused_prediction_heads_direct_gradients_and_state_roundtrip(model_factory):
    model = model_factory(concept_fuse_prediction_heads=True).double()
    other = deepcopy(model)
    other.config.concept_fuse_prediction_heads = False
    value = torch.randn(1, 5, 8, dtype=torch.float64, requires_grad=True)
    other_value = value.detach().clone().requires_grad_()
    result = model._prediction_logits(value)
    expected = other._prediction_logits(other_value)
    torch.testing.assert_close(result, expected, rtol=1e-12, atol=1e-12)
    result.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(value.grad, other_value.grad, rtol=1e-12, atol=1e-12)
    for a, b in zip(model.prediction_heads.parameters(), other.prediction_heads.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, rtol=1e-12, atol=1e-12)
    restored = ConceptLMQwen35MoEConfig.model_validate_json(model.config.model_dump_json())
    assert restored.concept_fuse_prediction_heads
    other.load_state_dict(model.state_dict(), strict=True)


@pytest.mark.parametrize("batch,gr", [(2, False), (8, False), (2, True)])
@pytest.mark.parametrize("merge", ["meanpooling", "conv", "csa"])
@pytest.mark.parametrize("fuse_heads", [False, True])
def test_batched_towers_share_layers_and_keep_sequence_boundaries(model_factory, batch, gr, merge, fuse_heads):
    model = model_factory(
        gr_config=GRConfig() if gr else None,
        concept_batch_towers=True,
        concept_fuse_prediction_heads=fuse_heads,
        concept_chunk_merge_method=merge,
    )
    reference = deepcopy(model)
    reference.config.concept_batch_towers = False
    inputs = [torch.randn(1, 8, 8, requires_grad=True) for _ in range(batch)]
    other_inputs = [value.detach().clone().requires_grad_() for value in inputs]
    labels = [torch.tensor([[1, 2, 3, 4, 5, 6, 7, -100]]) for _ in inputs]
    labels[-1][:] = -100
    sequences = [sequence(value) for value in inputs]
    # Same total length with different document partitions: no attention/context packing.
    sequences[-1].cu_seq_lens_q = torch.tensor([0, 2, 8], dtype=torch.int32)
    sequences[-1].cu_seq_lens_k = sequences[-1].cu_seq_lens_q
    sequences[-1].max_length_q = torch.tensor(6)
    sequences[-1].max_length_k = torch.tensor(6)
    sequences[-1].position_ids = torch.tensor([[0, 1, 0, 1, 2, 3, 4, 5]])
    other_sequences = [deepcopy(context) for context in sequences]
    for context, value in zip(other_sequences, other_inputs, strict=True):
        context.inputs_embeds = value
    calls = []
    handles = [
        layer.register_forward_pre_hook(lambda module, args, kwargs: calls.append(kwargs["seq_ctx"]), with_kwargs=True)
        for layer in model.layers.values()
    ]
    actual = model(sequences, contexts(model, labels), return_router_logits=True)
    for handle in handles:
        handle.remove()
    expected = reference(other_sequences, contexts(reference, labels), return_router_logits=True)
    assert len(calls) == model.config.num_hidden_layers
    assert all(isinstance(contexts_, list) and len(contexts_) == batch for contexts_ in calls)
    for tower in (calls[0], calls[-1]):
        for actual_ctx, original_ctx in zip(tower, sequences, strict=True):
            assert actual_ctx.inputs_embeds is original_ctx.inputs_embeds
            assert actual_ctx.cu_seq_lens_q is original_ctx.cu_seq_lens_q
            assert actual_ctx.position_ids is original_ctx.position_ids
    assert calls[1][-1].cu_seq_lens_q.tolist() == [0, 1, 4]
    for key in ("loss", "balancing_loss", "z_loss", "tokens_per_expert_global"):
        torch.testing.assert_close(getattr(actual, key), getattr(expected, key))
    for key in actual.extra_info:
        torch.testing.assert_close(actual.extra_info[key], expected.extra_info[key])
    for field in ("router_logits", "router_weights"):
        for key, value in getattr(actual, field).items():
            torch.testing.assert_close(value, getattr(expected, field)[key])
    (actual.loss + actual.balancing_loss).backward()
    (expected.loss + expected.balancing_loss).backward()
    for (name, param), (other_name, other) in zip(model.named_parameters(), reference.named_parameters(), strict=True):
        assert name == other_name
        if param.grad is None or other.grad is None:
            assert param.grad is None and other.grad is None, name
        else:
            torch.testing.assert_close(param.grad, other.grad, atol=3e-6, rtol=3e-5, msg=name)
    for value, other in zip(inputs, other_inputs, strict=True):
        torch.testing.assert_close(value.grad, other.grad, atol=3e-6, rtol=3e-5)


class EagerDenseLayer(EagerLayer):
    def forward(self, *hidden, position_embeddings, seq_ctx):
        if isinstance(seq_ctx, list):
            return tuple(
                super(EagerDenseLayer, self).forward(value, position_embeddings=positions, seq_ctx=context)[
                    "hidden_states"
                ]
                for value, positions, context in zip(hidden, position_embeddings, seq_ctx, strict=True)
            )
        return super().forward(hidden[0], position_embeddings=position_embeddings, seq_ctx=seq_ctx)["hidden_states"]


@pytest.mark.parametrize("batch", [1, 2, 8])
def test_batched_towers_accept_inherited_dense_tuple_contract(model_factory, batch):
    model = model_factory(concept_batch_towers=True, first_k_dense_replace=1)
    dense = EagerDenseLayer(model.config.hidden_size, model.config.n_routed_experts)
    dense.load_state_dict(model.layers["0"].state_dict())
    model.layers["0"] = dense
    reference = deepcopy(model)
    reference.config.concept_batch_towers = False
    values = [torch.randn(1, 8, 8) for _ in range(batch)]
    labels = [torch.tensor([[1, 2, 3, 4, 5, 6, 7, -100]]) for _ in values]
    actual = model([sequence(value) for value in values], contexts(model, labels))
    expected = reference([sequence(value) for value in values], contexts(reference, labels))
    torch.testing.assert_close(actual.loss, expected.loss)
    torch.testing.assert_close(actual.balancing_loss, expected.balancing_loss)
    torch.testing.assert_close(actual.z_loss, expected.z_loss)
    torch.testing.assert_close(actual.tokens_per_expert_global, expected.tokens_per_expert_global)
    (actual.loss + actual.balancing_loss).backward()
    (expected.loss + expected.balancing_loss).backward()
    for (name, param), (_, other) in zip(model.named_parameters(), reference.named_parameters(), strict=True):
        if param.grad is None or other.grad is None:
            assert param.grad is None and other.grad is None, name
        else:
            torch.testing.assert_close(param.grad, other.grad, atol=3e-6, rtol=3e-5, msg=name)


@pytest.mark.skipif(
    torch.cuda.device_count() < NCP_TEST_WORLD_SIZE, reason="NCP_TEST_WORLD_SIZE CUDA GPUs are required"
)
def test_real_batched_towers_kda_moe_distributed_engine(tmp_path):
    """Qualify opt-in layer batching with actual KDA, MoE, FSDP and engine
    updates."""
    torch.multiprocessing.spawn(
        _real_kda_engine_worker,
        args=((tmp_path / "batched-kda-rendezvous").as_uri(), NCP_TEST_WORLD_SIZE, True),
        nprocs=NCP_TEST_WORLD_SIZE,
        join=True,
    )


def test_prediction_fusion_keeps_full_backward_pre_hooks(model_factory):
    model = model_factory(concept_fuse_prediction_heads=True)
    calls = []
    handle = model.prediction_heads[0].register_full_backward_pre_hook(lambda *args: calls.append("backward_pre"))
    try:
        model._prediction_logits(torch.randn(1, 4, 8, requires_grad=True)).square().sum().backward()
        assert calls == ["backward_pre"]
    finally:
        handle.remove()


@pytest.mark.skipif(
    torch.cuda.device_count() < NCP_TEST_WORLD_SIZE, reason="NCP_TEST_WORLD_SIZE CUDA GPUs are required"
)
def test_real_batched_towers_sonic_packing_matches_unfused_engine(tmp_path):
    """Compare combined options with actual unfused Sonic/KDA/FSDP updates."""
    torch.multiprocessing.spawn(
        _real_kda_engine_worker,
        args=((tmp_path / "batched-sonic-rendezvous").as_uri(), NCP_TEST_WORLD_SIZE, True, True),
        nprocs=NCP_TEST_WORLD_SIZE,
        join=True,
    )


@pytest.mark.skipif(
    torch.cuda.device_count() < NCP_TEST_WORLD_SIZE, reason="NCP_TEST_WORLD_SIZE CUDA GPUs are required"
)
@pytest.mark.parametrize("merge_method", ["conv", "csa"])
def test_real_learned_merger_hybrid_muon_dcp_resume_next_update(tmp_path, monkeypatch, merge_method):
    """Qualify learned merger gradients, optimizer state and exact DCP
    restart."""
    assert NCP_TEST_WORLD_SIZE >= 2
    monkeypatch.setenv("XTUNER_DETERMINISTIC", "true")
    torch.multiprocessing.spawn(
        _real_hybrid_muon_dcp_worker,
        args=(
            (tmp_path / "learned-rendezvous").as_uri(),
            str(tmp_path / "learned-checkpoint"),
            NCP_TEST_WORLD_SIZE,
            merge_method,
        ),
        nprocs=NCP_TEST_WORLD_SIZE,
        join=True,
    )


@pytest.mark.parametrize("gr", [False, True])
@pytest.mark.parametrize("detach", [False, True])
def test_masked_teacher_excludes_tail_values_and_gradients(model_factory, gr, detach):
    model = model_factory(gr_config=GRConfig() if gr else None, concept_chunk_size=4, concept_detach_hlm_target=detach)
    labels = torch.tensor([[1, 2, -100, -100, -100, -100, -100, -100]])
    state = model._prepare_sequence(sequence(torch.randn(1, 8, 8)), contexts(model, [labels])[0], False)
    shape = (1, 8, 4, 8) if gr else (1, 8, 8)
    hidden = torch.randn(shape, requires_grad=True)
    state.hidden_states = hidden
    model._pool_concepts(state)
    target = model._concept_target_source(state)
    source = hidden.mean(-2) if gr else hidden
    torch.testing.assert_close(target[:, 0], source[:, :2].mean(1))
    torch.testing.assert_close(target[:, 1], torch.zeros_like(target[:, 1]))
    assert state.valid_concepts.tolist() == [[True, False]]
    changed = hidden.detach().clone()
    changed[:, 2:] = 1000 * torch.randn_like(changed[:, 2:])
    state.hidden_states = changed
    model._pool_concepts(state)
    other = model._concept_target_source(state)
    torch.testing.assert_close(target, other)
    # Both VQ inputs and the HLM teacher consume this same masked source.
    for value in (target, other):
        normalized = model.concept_hlm_target_norm(value)
        vq_input = model._prepare_vq_input(value, normalized)
        vectors, indices = model.concept_quantizer(vq_input.transpose(0, 1), quantize_only=True)
        if value is target:
            expected_vectors, expected_indices = vectors, indices
        else:
            torch.testing.assert_close(vectors, expected_vectors)
            torch.testing.assert_close(indices, expected_indices)
    if gr and detach:
        assert not target.requires_grad
    else:
        target.sum().backward()
        assert hidden.grad[:, :2].abs().sum() > 0
        assert not hidden.grad[:, 2:].any()


def test_masked_pool_documents_and_all_valid_equivalence():
    from xtuner.v1.module.concept.sequence import merge_chunks

    hidden = torch.randn(1, 12, 8, requires_grad=True)
    full, lengths = merge_chunks(hidden, [4, 8], 4)
    actual, actual_lengths = merge_chunks(hidden, [4, 8], 4, valid_tokens=torch.ones(1, 12, dtype=torch.bool))
    torch.testing.assert_close(full, actual)
    assert lengths == actual_lengths == [1, 2]
    mask = torch.tensor([[False] * 4 + [True, False, True, False] + [False] * 4])
    actual, _ = merge_chunks(hidden, [4, 8], 4, valid_tokens=mask)
    torch.testing.assert_close(actual[:, 1], hidden[:, [4, 6]].mean(1))
    assert not actual[:, [0, 2]].any()
    actual.sum().backward()
    assert not hidden.grad[~mask].any()


def test_gr_shift_false_rejected_even_after_unvalidated_copy():
    with pytest.raises(ValidationError, match="concept_shift_feature"):
        tiny_config(gr_config=GRConfig(), concept_shift_feature=False)
    cfg = tiny_config(gr_config=GRConfig())
    assert ConceptLMQwen35MoEGRConfig.model_validate_json(cfg.model_dump_json()).concept_shift_feature is True
    invalid = cfg.model_copy(update={"concept_shift_feature": False})
    with pytest.raises(ValueError, match="concept_shift_feature=True"):
        invalid.build()


@pytest.mark.parametrize("gr", [False, True])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("padding", [0, 2])
def test_qb_masks_follow_ncp_towers_and_packing(model_factory, monkeypatch, gr, packed, padding):
    from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEGate, _route_tokens
    from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig

    model = model_factory(
        gr_config=GRConfig() if gr else None,
        concept_batch_towers=True,
        **({"concept_pack_towers": packed} if gr else {}),
    )
    original = EagerLayer.forward
    routed_lengths = []

    def route(self, hidden, *, position_embeddings, seq_ctx):
        if not isinstance(hidden, list):
            values = hidden.mean(-2) if hidden.ndim == 4 else hidden
            routed_lengths.append(hidden.shape[1])
            _route_tokens(self, values, None, seq_ctx)
        return original(self, hidden, position_embeddings=position_embeddings, seq_ctx=seq_ctx)

    monkeypatch.setattr(EagerLayer, "forward", route)
    for layer in model.layers.values():
        layer.gate = MoEGate(
            hidden_size=8,
            n_routed_experts=3,
            num_experts_per_tok=1,
            router_config=NoAuxRouterConfig(
                scoring_func="sigmoid",
                bias_update_method="quantile",
                router_scaling_factor=1.0,
                norm_topk_prob=True,
                n_group=1,
                topk_group=1,
            ),
        )
        layer.experts = SimpleNamespace(uses_sonicmoe=True)
        with torch.no_grad():
            layer.gate.weight.normal_(0, 0.02)
            layer.gate.router.e_score_correction_bias.zero_()
        layer.gate.router.begin_router_step()
    labels = [torch.tensor([[1, 2, 3, 4, 5, 6, -100, -100]]), torch.tensor([[1, -100, -100, -100, -100, -100, 7, 8]])]
    inputs = [sequence(torch.randn(1, 8, 8)) for _ in labels]
    inputs[1].num_padding = padding  # Exclude padding even when its labels are not -100.
    losses = contexts(model, labels)
    for ctx in losses:
        ctx["z_loss"] = None
    model(inputs, losses)
    if gr and packed:
        # Padding prevents token-tower packing; concept contexts have no padding.
        assert routed_lengths == ([8, 8, 8, 8, 8] if padding else [16, 8, 16])
    else:
        assert routed_lengths == [8, 8, 4, 4, 8, 8]
    for index, count in enumerate((7, 4, 7) if padding else (9, 5, 9)):
        tracker = model.layers[str(index)].gate.router.quantile_tracker
        torch.testing.assert_close(tracker.histogram.sum(1), torch.full((3,), count, dtype=torch.int64))
    # Model-local copies must not leak target masks to the caller's attention contexts.
    assert all(ctx.router_valid_token_mask is None for ctx in inputs)


def test_qb_context_survives_copy_cat_and_recompute():
    from torch.utils.checkpoint import checkpoint

    from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEGate, _route_tokens
    from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig

    ids = torch.arange(8).reshape(1, 8)
    ctx = SequenceContext.from_input_ids((ids,), device="cpu")
    mask = torch.tensor([[True, False, True, False, False, False, False, False]])
    ctx = ctx.copy(router_valid_token_mask=mask)
    other = SequenceContext.from_input_ids((ids,), device="cpu")
    cat = SequenceContext.cat([ctx.copy(), other])
    expected = torch.cat([mask, torch.ones_like(mask)], dim=1)
    torch.testing.assert_close(cat.router_valid_token_mask, expected)
    torch.testing.assert_close(cat.copy().router_valid_token_mask, expected)
    torch.testing.assert_close(cat.chunk(2)[0].router_valid_token_mask, mask)
    torch.testing.assert_close(cat.to("cpu").router_valid_token_mask, expected)
    layer = SimpleNamespace(
        gate=MoEGate(
            hidden_size=8,
            n_routed_experts=3,
            num_experts_per_tok=1,
            router_config=NoAuxRouterConfig(
                scoring_func="sigmoid",
                bias_update_method="quantile",
                router_scaling_factor=1.0,
                norm_topk_prob=True,
                n_group=1,
                topk_group=1,
            ),
        ),
        experts=SimpleNamespace(uses_sonicmoe=True),
    )
    with torch.no_grad():
        layer.gate.weight.normal_(0, 0.1)
        layer.gate.router.e_score_correction_bias.zero_()
    value = torch.randn(1, 16, 8, requires_grad=True)
    results = []
    for replay in (False, True):
        layer.gate.router.e_score_correction_bias.zero_()
        layer.gate.router.begin_router_step()

        def forward(x):
            return _route_tokens(layer, x, None, cat)["topk_weights"]

        output = checkpoint(forward, value, use_reentrant=True) if replay else forward(value)
        output.sum().backward()
        tracker = layer.gate.router.quantile_tracker
        torch.testing.assert_close(tracker.histogram.sum(1), torch.full((3,), 10, dtype=torch.int64))
        hist = tracker.histogram.clone()
        layer.gate.router.finish_router_step(None)
        results.append((hist, layer.gate.router.e_score_correction_bias.clone()))
    torch.testing.assert_close(results[0], results[1])


@pytest.mark.parametrize("gr", [False, True])
@pytest.mark.parametrize("merge_method", ["meanpooling", "first", "last", "conv", "csa"])
def test_masked_teacher_preserves_vq_hlm_gradients_under_tail_perturbation(model_factory, gr, merge_method):
    from xtuner.v1.loss.hlm_loss import hlm_loss_numerator
    from xtuner.v1.loss.vq_loss import vq_loss_stats

    model = model_factory(
        gr_config=GRConfig() if gr else None, concept_chunk_size=4, concept_chunk_merge_method=merge_method
    )
    labels = torch.tensor([[1, 2, 3, 4, 1, 2, -100, -100, 3, 4, 5, 6] * 2])
    ctx = SequenceContext.from_input_ids((torch.arange(12).reshape(1, 12),) * 2, device="cpu")
    shape = (1, 24, 4, 8) if gr else (1, 24, 8)
    hidden = torch.randn(shape)
    changed = hidden.clone()
    changed[labels == -100] = 1000 * torch.randn_like(changed[labels == -100])
    prediction = torch.randn(1, 6, 8, requires_grad=True)
    books = tuple(model.concept_quantizer.codebook)
    results = []
    for value in (hidden, changed):
        state = model._prepare_sequence(ctx, contexts(model, [labels])[0], False)
        state.hidden_states = value
        model._prepare_concepts([state], batched=False)
        expected = [True, True, True] if merge_method == "meanpooling" else [True, False, True]
        assert state.valid_concepts.tolist() == [expected * 2]
        vq, _, _ = vq_loss_stats(
            state.vq_vectors,
            state.vq_input.transpose(0, 1),
            state.valid_concepts.transpose(0, 1),
            model.config.concept_commitment_cost,
        )
        hlm = hlm_loss_numerator(
            prediction,
            state.hlm_target,
            state.concept_lengths,
            state.valid_concepts,
            model.concept_vq_pred_norm,
            detach_target=True,
        )
        results.append((vq.detach(), hlm.detach(), torch.autograd.grad(vq + hlm, (prediction, *books))))
    torch.testing.assert_close(results[0], results[1])
    assert results[0][2][0].abs().sum() > 0
    assert sum(grad.abs().sum() for grad in results[0][2][1:]) > 0
