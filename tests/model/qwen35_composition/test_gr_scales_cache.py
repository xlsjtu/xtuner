"""Scales reuse, gradients and decoder plumbing; execute inside the job."""

import copy
from dataclasses import replace
from types import MethodType, SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEDecoderLayer
from xtuner.v1.module.residual.gated_residual import GatedResidualBlock, GRConfig, GRContext

from ._config import build_config


class TestGRScalesCache:
    @pytest.mark.parametrize("variant", ["r1", "n1", "x1"])
    def test_config_preserves_policy(self, tmp_path, variant):
        cfg = build_config(tmp_path, variant).model_cfg
        assert not cfg.gr_config.checkpoint_cache_scales
        cfg.gr_config = replace(cfg.gr_config, checkpoint_cache_scales=True)
        cfg.validate_gr()
        restored = type(cfg).model_validate_json(cfg.model_dump_json())
        assert restored.gr_config.checkpoint_cache_scales
        cfg.gr_config = replace(cfg.gr_config, checkpoint_cache_scales=False, checkpoint_cache_flat=True)
        with pytest.raises(ValueError, match="cached normalized inputs"):
            cfg.validate_gr()

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("compiled", [False, True])
    @pytest.mark.parametrize("outer", [False, True])
    def test_scales_gradients(self, dtype, compiled, outer, monkeypatch):
        # FP32 reference validation must not mix TF32 and full-precision matmuls.
        # This test-local setting is restored; production BF16 runs are unchanged.
        if dtype == torch.float32:
            monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
        if compiled and not torch.cuda.is_available():
            pytest.skip("Real production-mode compilation requires the CUDA job")
        device = "cuda" if compiled else "cpu"
        torch.manual_seed(123)
        baseline = GatedResidualBlock(16, GRConfig()).to(device=device, dtype=dtype)
        candidate = copy.deepcopy(baseline)
        candidate.checkpoint_cache_scales = True
        candidate.compile_route = compiled
        candidate.compile_mode = "max-autotune-no-cudagraphs"
        candidate.allow_eager_fallback = False
        x = torch.randn(2, 7, 4, 16, device=device, dtype=dtype, requires_grad=True)
        delta = torch.randn(2, 7, 16, device=device, dtype=dtype, requires_grad=True)
        y = x.detach().clone().requires_grad_()
        other_delta = delta.detach().clone().requires_grad_()

        def run(block, branches, independent_delta):
            values, context = block.read(branches)
            return block.write(branches, values.tanh() + independent_delta, context)

        expected = run(baseline, x, delta)

        def fn(branches, d):
            return run(candidate, branches, d)

        actual = checkpoint(fn, y, other_delta, use_reentrant=True) if outer else fn(y, other_delta)
        weights = torch.randn_like(expected)
        (expected * weights).float().sum().backward()
        (actual * weights).float().sum().backward()
        tolerance = {"atol": 2e-2, "rtol": 2e-2} if dtype == torch.bfloat16 else {"atol": 3e-5, "rtol": 3e-4}
        for a, b in [(actual, expected), (y.grad, x.grad), (other_delta.grad, delta.grad)]:
            torch.testing.assert_close(a, b, **tolerance)
        for (name, a), (_, b) in zip(candidate.named_parameters(), baseline.named_parameters()):
            assert a.grad is not None and b.grad is not None, name
            torch.testing.assert_close(a.grad, b.grad, **tolerance)
        assert not candidate._compile_failed

    def test_scales_write_bypasses_recompute_and_stage_read(self, monkeypatch):
        block = GatedResidualBlock(16, GRConfig(checkpoint_cache_scales=True))
        functions = block._functions()
        calls = []
        original = functions.write_scales

        def write(*args):
            calls.append("scales")
            return original(*args)

        def forbidden(*args):
            raise AssertionError("old write recompute path used")

        monkeypatch.setattr(
            block, "_functions", lambda: replace(functions, write_scales=write, write_recompute=forbidden)
        )
        for _ in range(2):
            x = torch.randn(2, 7, 4, 16, requires_grad=True)

            def run(branches):
                values, context = block.read(branches)
                assert context.scales is not None and context.flat is None
                return block.write(branches, values.tanh(), context)

            checkpoint(run, x, use_reentrant=True).sum().backward()
        assert len(calls) == 4  # original forward and outer recompute per invocation
        mixer = GatedResidualBlock(16, GRConfig(checkpoint_cache_scales=True), use_combine=False)
        _, ctx = mixer.read(torch.randn(2, 7, 4, 16, requires_grad=True))
        assert ctx.scales is None and ctx.flat is None

    def test_post_moe_context_is_call_local(
        self,
    ):
        received = []

        class Writer:
            def write(self, residual, delta, context):
                received.append(context)
                return residual + delta

        layer = SimpleNamespace(n_shared_experts=0, mlp_gr=Writer(), hidden_factor=2)
        contexts = [GRContext(), GRContext()]
        for ctx in contexts:
            result = MoEDecoderLayer._post_moe_forward(layer, torch.ones(2), torch.ones(2), None, ctx)
            torch.testing.assert_close(result, torch.full((2,), 3.0))
        assert received == contexts
        layer.mlp_gr = None
        torch.testing.assert_close(
            MoEDecoderLayer._post_moe_forward(layer, torch.ones(2), torch.ones(2), None),
            torch.full((2,), 3.0),
        )

    def test_attention_and_sonicmoe_preserve_matching_context(self):
        from xtuner.v1.utils import ForwardState

        class Route:
            def __init__(self):
                self.contexts = []
                self.written = []

            def read(self, branches):
                context = GRContext(scales=torch.ones(1))
                self.contexts.append(context)
                return branches, context

            def write(self, branches, delta, context):
                assert context is self.contexts[-1]
                self.written.append(context)
                return branches + delta

        class Gate:
            router = SimpleNamespace()

            def __call__(self, hidden_states, rollout_routed_experts=None, **kwargs):
                return {"topk_ids": None, "topk_weights": None, "router_weights": None}

        attn, mlp = Route(), Route()
        layer = SimpleNamespace(
            attn_gr=attn,
            mlp_gr=mlp,
            input_layernorm=lambda x: x,
            post_attention_layernorm=lambda x: x,
            self_attn=lambda **kwargs: {"projected_output": kwargs["hidden_states"]},
            gate=Gate(),
            n_shared_experts=0,
            hidden_factor=1,
            experts=SimpleNamespace(forward_routed=lambda x, *args: x),
        )
        layer._post_moe_forward = lambda **kwargs: MoEDecoderLayer._post_moe_forward(layer, **kwargs)
        for _ in range(2):
            residual, values, router, _, context = MoEDecoderLayer._pre_moe_forward(
                layer,
                torch.ones(1, 2, 3),
                SimpleNamespace(rollout_routed_experts=None),
                (torch.empty(0), torch.empty(0)),
                ForwardState.TRAINING,
            )
            MoEDecoderLayer._sonicmoe_forward(layer, values, residual, router, context)
        assert len(attn.written) == len(mlp.written) == 2
        assert attn.written[0] is not attn.written[1]
        assert mlp.written[0] is not mlp.written[1]


@pytest.mark.parametrize("cache_scales", [False, True])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_sonicmoe_merged_gr_context_outputs_and_gradients(monkeypatch, cache_scales, batch_size):
    monkeypatch.setenv("XTUNER_ACTIVATION_OFFLOAD", "0")
    torch.manual_seed(123)

    class Gate:
        router = SimpleNamespace()

        def __call__(self, hidden_states, *args):
            tokens = hidden_states.shape[0] * hidden_states.shape[1]
            return {
                "logits": torch.zeros(tokens, 1),
                "router_weights": torch.ones(tokens, 1),
                "topk_ids": torch.zeros(tokens, 1, dtype=torch.long),
                "topk_weights": torch.ones(tokens, 1),
            }

    class Experts:
        def __init__(self, merge):
            self.sonicmoe = SimpleNamespace(config=SimpleNamespace(merge_micro_batches=merge, routing_mode="general"))
            self.calls = 0

        def forward_routed(self, hidden_states, *args):
            self.calls += 1
            return hidden_states.tanh()

    def make_layer():
        config = GRConfig(checkpoint_cache_scales=cache_scales)
        layer = SimpleNamespace(
            attn_gr=GatedResidualBlock(16, config),
            mlp_gr=GatedResidualBlock(16, config),
            input_layernorm=lambda x: x,
            post_attention_layernorm=lambda x: x,
            self_attn=lambda **kwargs: {"projected_output": kwargs["hidden_states"] * 0.2},
            gate=Gate(),
            n_shared_experts=0,
            hidden_factor=0.7,
            experts=Experts(False),
        )
        return layer

    reference = make_layer()
    packed = copy.deepcopy(reference)
    packed.experts.sonicmoe.config.merge_micro_batches = True
    for layer in (reference, packed):
        for name in ("_pre_moe_forward", "_post_moe_forward", "_sonicmoe_forward", "_build_micro_batch_output"):
            setattr(layer, name, MethodType(getattr(MoEDecoderLayer, name), layer))
    inputs = [torch.randn(batch_size, 3, 4, 16, requires_grad=True) for _ in range(2)]
    others = [x.detach().clone().requires_grad_() for x in inputs]
    contexts = [SimpleNamespace(rollout_routed_experts=None) for _ in inputs]
    positions = [(torch.empty(0), torch.empty(0)) for _ in inputs]
    expected = MoEDecoderLayer._sonicmoe_micro_batch_forward(reference, inputs, contexts, positions)
    actual = MoEDecoderLayer._sonicmoe_micro_batch_forward(packed, others, contexts, positions)
    weights = [torch.randn_like(x) for x in inputs]
    for a, b in zip(actual["hidden_states"], expected["hidden_states"], strict=True):
        torch.testing.assert_close(a, b, atol=3e-5, rtol=3e-4)
    sum((x * w).sum() for x, w in zip(expected["hidden_states"], weights, strict=True)).backward()
    sum((x * w).sum() for x, w in zip(actual["hidden_states"], weights, strict=True)).backward()
    for x, y in zip(inputs, others, strict=True):
        torch.testing.assert_close(x.grad, y.grad, atol=3e-5, rtol=3e-4)
    for name in ("attn_gr", "mlp_gr"):
        for a, b in zip(getattr(reference, name).parameters(), getattr(packed, name).parameters(), strict=True):
            assert a.grad is not None and b.grad is not None
            torch.testing.assert_close(a.grad, b.grad, atol=3e-5, rtol=3e-4)
    assert reference.experts.calls == 2
    assert packed.experts.calls == 1
