# Copyright (c) OpenMMLab. All rights reserved.
"""Expert-only packing against independent token/expert equations."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEActFnConfig, MoEBlock, MoEDecoderLayer, MoEGate
from xtuner.v1.module.moe_backend import SonicMoEBackendConfig
from xtuner.v1.module.residual.gated_residual import GatedResidualBlock, GRConfig
from xtuner.v1.module.router.greedy import GreedyRouterConfig
from xtuner.v1.utils import ForwardState


class DocumentAttention(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)
        self.contexts = []

    def forward(self, hidden_states, seq_ctx, **kwargs):
        self.contexts.append(seq_ctx)
        lengths = (seq_ctx.cu_seq_lens_q[1:] - seq_ctx.cu_seq_lens_q[:-1]).tolist()
        parts = hidden_states.split(lengths, dim=1)
        result = torch.cat([part.cumsum(1) for part in parts], dim=1)
        return {"projected_output": self.proj(result) * 0.05}


class ReferenceRouter(nn.Module):
    # CPU reference: master's GPU router calls histc on Long CUDA indices.
    def forward(self, logits, rollout_routed_experts=None):
        probabilities = logits.softmax(-1)
        values, indices = probabilities.topk(2, dim=-1)
        values = values / values.sum(-1, keepdim=True)
        return {"logits": logits, "router_weights": probabilities, "topk_ids": indices, "topk_weights": values}


class ReferenceExperts(nn.Module):
    def __init__(self, hidden, intermediate, config):
        super().__init__()
        self.sonicmoe = SimpleNamespace(config=config)
        self.uses_sonicmoe = True
        self.w1 = nn.Parameter(torch.randn(3, intermediate * 2, hidden) * 0.1)
        self.w2 = nn.Parameter(torch.randn(3, hidden, intermediate) * 0.1)
        self.calls = 0
        self.router_weights_history = []

    def forward_routed(self, hidden, ids, scores, router_weights):
        self.calls += 1
        self.router_weights_history.append(router_weights)
        result = torch.zeros_like(hidden)
        for expert in range(3):
            tokens, slots = torch.where(ids == expert)
            gate, up = F.linear(hidden[tokens], self.w1[expert]).chunk(2, -1)
            output = F.linear(F.silu(gate) * up, self.w2[expert])
            result = result.index_add(0, tokens, output * scores[tokens, slots, None].to(output))
        return result


def build_layer(shared, *, cuda=False):
    hidden = 128 if cuda else 8
    layer = MoEDecoderLayer.__new__(MoEDecoderLayer)
    nn.Module.__init__(layer)
    layer.layer_idx = 0
    layer.n_shared_experts = shared
    layer.hidden_factor = 0.7
    layer.attn_gr = None
    layer.mlp_gr = None
    layer.input_layernorm = nn.RMSNorm(hidden)
    layer.post_attention_layernorm = nn.RMSNorm(hidden)
    layer.self_attn = DocumentAttention(hidden)
    layer.gate = MoEGate(
        hidden_size=hidden,
        n_routed_experts=3,
        num_experts_per_tok=2,
        router_config=GreedyRouterConfig(scoring_func="softmax", norm_topk_prob=True, router_scaling_factor=1.0),
    )
    with torch.no_grad():
        layer.gate.weight.normal_(std=0.1)
    layer.with_shared_expert_gate = bool(shared)
    layer.shared_expert_gate = nn.Linear(hidden, 1, bias=False) if shared else None
    layer.shared_experts = (
        nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden)) if shared else None
    )
    config = SonicMoEBackendConfig()
    if cuda:
        layer.experts = MoEBlock(
            hidden_size=hidden,
            moe_intermediate_size=128,
            n_routed_experts=3,
            moe_act_fn_cfg=MoEActFnConfig(),
            expert_backend="sonicmoe",
            sonicmoe_cfg=config,
        )
        with torch.no_grad():
            for parameter in layer.experts.parameters():
                parameter.normal_(std=0.02)
        layer = layer.cuda().bfloat16()
    else:
        layer.gate.router = ReferenceRouter()
        layer.experts = ReferenceExperts(hidden, 6, config)
    return layer


def run_pair(reference, packed, count, *, offload=False, batch_size=1, cuda_tolerance=None):
    device, dtype = next(reference.parameters()).device, next(reference.parameters()).dtype
    hidden = reference.input_layernorm.weight.numel()
    inputs = [torch.randn(batch_size, 8, hidden, device=device, dtype=dtype, requires_grad=True) for _ in range(count)]
    others = [value.detach().clone().requires_grad_() for value in inputs]
    bounds = torch.tensor([0, 4, 8], device=device, dtype=torch.int32)
    contexts = [
        SequenceContext(
            input_ids=None,
            inputs_embeds=value,
            cu_seq_lens_q=bounds,
            cu_seq_lens_k=bounds,
            max_length_q=4,
            max_length_k=4,
            position_ids=torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]], device=device).repeat(batch_size, 1),
            device=device,
        )
        for value in inputs
    ]
    positions = [(torch.empty(0, device=device), torch.empty(0, device=device)) for _ in inputs]
    a = reference(inputs, seq_ctx=contexts, position_embeddings=positions)
    b = packed(others, seq_ctx=contexts, position_embeddings=positions)
    tolerance = dict(rtol=0.04, atol=0.004) if device.type == "cuda" else dict(rtol=2e-5, atol=2e-6)
    if cuda_tolerance is not None and device.type == "cuda":
        tolerance = cuda_tolerance
    for key in a:
        for first, second in zip(a[key], b[key], strict=True):
            torch.testing.assert_close(first, second, **tolerance)
    assert packed.self_attn.contexts == contexts
    # Unequal masks and an empty context: losses retain their original statistical units.
    weights = [torch.ones(batch_size, 8, 1, device=device) for _ in inputs]
    weights[0][:, :2] = 0
    if count > 1:
        weights[-1].zero_()
    sum((value.float().square() * weight).sum() for value, weight in zip(a["hidden_states"], weights)).backward()
    sum((value.float().square() * weight).sum() for value, weight in zip(b["hidden_states"], weights)).backward()
    for first, second in zip(inputs, others, strict=True):
        torch.testing.assert_close(first.grad, second.grad, **tolerance)
    for (name, first), (other_name, second) in zip(
        reference.named_parameters(), packed.named_parameters(), strict=True
    ):
        assert name == other_name
        assert first.grad is not None and second.grad is not None, name
        assert torch.isfinite(second.grad).all(), name
        torch.testing.assert_close(
            first.grad, second.grad, msg=lambda message, name=name: f"{name}\n{message}", **tolerance
        )
    if device.type == "cpu":
        expected_calls = count if offload or packed.experts.sonicmoe.config.routing_mode != "general" else 1
        assert reference.experts.calls == count
        assert packed.experts.calls == expected_calls
        if expected_calls == 1 and count > 1:
            assert packed.experts.router_weights_history == [None]


@pytest.mark.parametrize("count", [1, 2, 8])
@pytest.mark.parametrize("shared", [0, 1])
@pytest.mark.parametrize("mode,offload", [("general", False), ("general", True), ("token_rounding", False)])
def test_expert_pack_keeps_contexts_outputs_gradients_and_fallbacks(monkeypatch, count, shared, mode, offload):
    monkeypatch.setenv("XTUNER_ACTIVATION_OFFLOAD", "1" if offload else "0")
    torch.manual_seed(18)
    reference = build_layer(shared)
    reference.experts.sonicmoe.config.routing_mode = mode
    packed = deepcopy(reference)
    packed.experts.sonicmoe.config.merge_micro_batches = True
    assert set(reference.state_dict()) == set(packed.state_dict())
    run_pair(reference, packed, count, offload=offload)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="SonicMoE CUDA runtime required")
@pytest.mark.parametrize("count", [1, 2, 8])
def test_real_sonic_kernel_packed_outputs_all_gradients(count, monkeypatch):
    monkeypatch.setenv("XTUNER_ACTIVATION_OFFLOAD", "0")
    torch.manual_seed(33)
    reference = build_layer(1, cuda=True)
    packed = deepcopy(reference)
    packed.experts.sonicmoe.config.merge_micro_batches = True
    # Merged shared-expert GEMMs change BF16 accumulation order. The CPU reference
    # and all unmerged comparisons keep their original strict tolerances.
    run_pair(reference, packed, count, cuda_tolerance=dict(rtol=0.1, atol=0.02))


def test_compiled_sonic_path_retains_independent_expert_calls(monkeypatch):
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    reference = build_layer(1)
    packed = deepcopy(reference)
    packed.experts.sonicmoe.config.merge_micro_batches = True
    run_pair(reference, packed, 2, offload=True)


def test_expert_pack_preserves_batch_and_microbatch_token_order():
    torch.manual_seed(41)
    reference = build_layer(1)
    packed = deepcopy(reference)
    packed.experts.sonicmoe.config.merge_micro_batches = True
    run_pair(reference, packed, 2, batch_size=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Fullgraph CUDA validation required")
@pytest.mark.parametrize(("checkpoint_route", "direct"), [(True, "0"), (False, "1")])
def test_compiled_pre_moe_returns_matching_gr_context(monkeypatch, checkpoint_route, direct):
    monkeypatch.setenv("XTUNER_GR_NESTED_REPLAY_DIRECT", direct)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    torch.manual_seed(43)

    class PointAttention(nn.Module):
        def forward(self, hidden_states, **kwargs):
            return {"projected_output": hidden_states * 0.2}

    layer = build_layer(1)
    layer.self_attn = PointAttention()
    hidden = layer.input_layernorm.weight.numel()
    config = GRConfig(checkpoint_cache_scales=True, checkpoint_route=checkpoint_route)
    layer.attn_gr = GatedResidualBlock(hidden, config)
    layer.mlp_gr = GatedResidualBlock(hidden, config)
    layer = layer.cuda()
    eager = deepcopy(layer)
    x = torch.randn(1, 8, 4, hidden, device="cuda", requires_grad=True)
    y = x.detach().clone().requires_grad_()
    positions = (torch.empty(0, device="cuda"), torch.empty(0, device="cuda"))

    def sequence_for(value):
        batch = value.shape[0]
        bounds = torch.tensor([0, 4, 8], device=value.device, dtype=torch.int32)
        return SequenceContext(
            input_ids=None,
            inputs_embeds=value.mean(dim=-2),
            cu_seq_lens_q=bounds,
            cu_seq_lens_k=bounds,
            max_length_q=4,
            max_length_k=4,
            position_ids=torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]], device=value.device).repeat(batch, 1),
            device=value.device,
        )

    def run(subject, states, seq_ctx, pre_forward):
        residual, routed, _, _, context = pre_forward(
            hidden_states=states,
            seq_ctx=seq_ctx,
            position_embeddings=positions,
            state=ForwardState.TRAINING,
        )
        assert context is not None and context.scales is not None
        written = subject.mlp_gr.write(residual, routed, context)
        return residual, routed, context.scales, written

    expected = run(eager, y, sequence_for(y), eager._pre_moe_forward)
    compiled = torch.compile(layer._pre_moe_forward, fullgraph=True, dynamic=False)
    actual = run(layer, x, sequence_for(x), compiled)
    tolerance = {"rtol": 3e-5, "atol": 3e-4}
    for first, second in zip(actual, expected, strict=True):
        torch.testing.assert_close(first, second, **tolerance)
    expected[-1].float().square().mean().backward()
    actual[-1].float().square().mean().backward()
    torch.testing.assert_close(x.grad, y.grad, **tolerance)
    for name in ("attn_gr", "mlp_gr"):
        for first, second in zip(getattr(layer, name).parameters(), getattr(eager, name).parameters(), strict=True):
            assert first.grad is not None and second.grad is not None
            torch.testing.assert_close(first.grad, second.grad, **tolerance)
