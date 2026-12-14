"""CPU controls for NCP composition; GPU kernels are tested by the campaign."""

import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.engine import train_engine
from xtuner.v1.loss import CELossConfig, LMHeadLossContext, ce_loss
from xtuner.v1.loss.aux_loss import AuxLossConfig
from xtuner.v1.model import base as model_base
from xtuner.v1.model.moe.qwen3_5_ncp import Qwen3_5_NCPMoE, calibrated_auxiliary
from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEGate
from xtuner.v1.module.residual.gated_residual import GatedResidualBlock
from xtuner.v1.module.router.noaux_router import NoAuxRouter

from ._config import build_config


class CPUStage(nn.Module):
    """Tiny causal sublayer using real GR and real QB instead of GPU
    kernels."""

    def __init__(self, cfg):
        super().__init__()
        self.attn_gr = GatedResidualBlock(cfg.hidden_size, cfg.gr_config)
        self.mlp_gr = GatedResidualBlock(cfg.hidden_size, cfg.gr_config)
        self.gate = MoEGate(
            hidden_size=cfg.hidden_size, n_routed_experts=4, num_experts_per_tok=2, router_config=cfg.router
        ).to("cpu")
        nn.init.normal_(self.gate.weight, std=0.02)
        self.gate.router.e_score_correction_bias.zero_()
        self.recompute = False
        self.list_calls = 0

    def forward(self, states, seq_ctx, position_embeddings):
        if isinstance(states, list):
            assert all(state.shape == states[0].shape for state in states)
            self.list_calls += 1
            outputs = [
                self.forward(state, seq_ctx=context, position_embeddings=position)
                for state, context, position in zip(states, seq_ctx, position_embeddings)
            ]
            return {key: [output[key] for output in outputs] for key in outputs[0]}

        def body(states):
            read, context = self.attn_gr.read(states)
            pieces = []
            for start, end in zip(seq_ctx.cu_seq_lens_q[:-1], seq_ctx.cu_seq_lens_q[1:]):
                piece = read[:, start:end]
                pieces.append(
                    piece.cumsum(1) / torch.arange(1, piece.shape[1] + 1, device=piece.device).view(1, -1, 1)
                )
            states = self.attn_gr.write(states, torch.cat(pieces, 1), context)
            read, context = self.mlp_gr.read(states)
            routed = self.gate(read, valid_token_mask=seq_ctx.mask)
            mix = (routed["topk_weights"] * (routed["topk_ids"] + 1)).sum(-1).view(1, -1, 1)
            states = self.mlp_gr.write(states, read * mix, context)
            return states, routed["logits"], routed["router_weights"], routed["topk_ids"]

        result = checkpoint(body, states, use_reentrant=True) if self.recompute else body(states)
        return dict(zip(("hidden_states", "router_logits", "router_weights", "router_topk_ids"), result))


class Head(nn.Linear):
    def forward(self, hidden, labels):
        if isinstance(labels, LMHeadLossContext):
            return labels(hidden, self.weight, self.bias)
        logits = super().forward(hidden)
        loss = (
            F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="sum") / labels.numel()
            if labels is not None
            else None
        )
        return loss, (logits, {})


def small_model(tmp_path, monkeypatch):
    cfg = build_config(tmp_path, "n1").model_cfg.model_copy(
        update={
            "hidden_size": 16,
            "vocab_size": 32,
            "num_hidden_layers": 3,
            "concept_encoder_layers": 1,
            "concept_predictor_layers": 1,
            "concept_decoder_layers": 1,
            "concept_num_codebooks": 4,
            "concept_codebook_size": 8,
            "rms_norm_type": "default",
        }
    )
    model = Qwen3_5_NCPMoE.__new__(Qwen3_5_NCPMoE)
    nn.Module.__init__(model)
    model.config = cfg
    model.longcat_ngram = None
    model._configure_model_specific_layers()
    model.embed_tokens = nn.Embedding(32, 16)
    model.layers = nn.ModuleDict({str(i): CPUStage(cfg) for i in range(3)})
    model.norm = nn.LayerNorm(16)
    model.lm_head = Head(16, 32, bias=False)
    model.rotary_emb = lambda hidden, positions: (None, None)
    # GPU RMSNorm kernels are outside this CPU composition test.
    model.concept_vq_input_norm = nn.LayerNorm(16)
    model.concept_vq_pred_norm = nn.LayerNorm(16)
    model.aux_loss = AuxLossConfig().build(n_routed_experts=4, num_experts_per_tok=2)
    return model


def context(ids, lengths=None):
    lengths = lengths or [ids.shape[1]]
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    return SequenceContext(
        input_ids=ids,
        cu_seq_lens_q=cu,
        cu_seq_lens_k=cu,
        max_length_q=max(lengths),
        max_length_k=max(lengths),
        position_ids=torch.cat([torch.arange(n) for n in lengths]).unsqueeze(0),
        device="cpu",
    )


def begin(model):
    for layer in model.layers.values():
        layer.gate.router.quantile_tracker.begin_step(layer.gate.router.e_score_correction_bias)


def ncp_losses(contexts):
    config = CELossConfig(mode="eager")
    labels = [context.input_ids for context in contexts]
    losses = [config.build({"shifted_labels": label.clone()}) for label in labels]
    LMHeadLossContext.build_batches(losses)
    denominator = torch.stack([label.ne(config.ignore_idx).sum().float() for label in labels]).sum()
    return [
        {
            "lm": loss,
            "ncp": {"denominator": denominator, "mask": label.ne(config.ignore_idx)},
        }
        for loss, label in zip(losses, labels)
    ]


class TestN1:
    def test_real_meta_model_and_parameter_ownership(self, tmp_path, monkeypatch):
        monkeypatch.setattr(torch.cuda, "Stream", lambda *a, **kw: None)
        cfg = build_config(tmp_path, "n1").model_cfg
        with torch.device("meta"):
            model = cfg.build()
        assert len(model.layers) == 48
        # Source2f818c3a replaced18predictor MHA layers with KDA; V7.md retained the old count.
        assert sum(parameter.numel() for parameter in model.parameters()) == 42_145_740_416
        assert sum(isinstance(m, GatedResidualBlock) for m in model.modules()) == 99
        assert sum(isinstance(m, NoAuxRouter) for m in model.modules()) == 48
        assert len(model.concept_quantizer.codebook) == 32
        assert model.concept_quantizer.codebook[0].shape == (128, 64)
        assert len(list(model.parameters())) == len({id(p) for p in model.parameters()})

    def test_auxiliary_accumulation_gradient_invariance(self):
        x = torch.arange(1.0, 17.0, requires_grad=True)
        a = sum(calibrated_auxiliary(x.square().sum(), x.sum(), x.new_tensor(64), 4, 1, 1))
        b = sum(sum(calibrated_auxiliary(p.square().sum(), p.sum(), x.new_tensor(64), 4, 1, 1)) for p in x.chunk(4))
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(torch.autograd.grad(a, x)[0], torch.autograd.grad(b, x)[0])

    def test_causality_and_packed_document_isolation(self, tmp_path, monkeypatch):
        torch.manual_seed(42)
        model = small_model(tmp_path, monkeypatch).eval()
        ids = torch.randint(0, 32, (1, 24))
        original = model._forward(context(ids, [12, 12]), None).logits
        changed = ids.clone()
        changed[:, 7:12] = (changed[:, 7:12] + 1) % 32
        other = model._forward(context(changed, [12, 12]), None).logits
        torch.testing.assert_close(original[:, :7], other[:, :7])
        torch.testing.assert_close(original[:, 12:], other[:, 12:])

    def test_recompute_histograms_and_losses(self, tmp_path, monkeypatch):
        torch.manual_seed(45)
        direct = small_model(tmp_path, monkeypatch)
        replay = copy.deepcopy(direct)
        for layer in replay.layers.values():
            layer.recompute = True
        ids = torch.randint(0, 32, (1, 16))
        losses = {
            "lm": ids,
            "ncp": {"denominator": torch.tensor(16.0), "mask": torch.ones_like(ids, dtype=torch.bool)},
        }
        results = []
        for model in (direct, replay):
            begin(model)
            output = model._forward(context(ids), losses)
            output.loss.backward()
            results.append(output)
            for i, count in enumerate((16, 4, 16)):
                assert torch.equal(
                    model.layers[str(i)].gate.router.quantile_tracker.histogram.sum(1), torch.full((4,), count)
                )
        torch.testing.assert_close(results[0].loss, results[1].loss)
        torch.testing.assert_close(
            results[0].loss.detach(),
            sum(results[0].extra_info[key] for key in ("ncp_lm_loss", "ncp_vq_loss", "ncp_hlm_loss")),
        )
        for a, b in zip(direct.parameters(), replay.parameters()):
            assert (a.grad is None) == (b.grad is None)
            if a.grad is not None:
                torch.testing.assert_close(a.grad, b.grad, atol=1e-5, rtol=1e-4)

    def test_engine_counts_objective_once_and_preserves_component_logs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        torch.manual_seed(46)
        direct = small_model(tmp_path, monkeypatch).eval()
        through_engine = copy.deepcopy(direct)
        batches = []
        for _ in range(2):
            ids = torch.randint(0, 32, (1, 16))
            batches.append(
                {
                    "seq_ctx": context(ids),
                    "loss_ctx": {
                        "lm": ids,
                        "ncp": {"denominator": torch.tensor(32.0), "mask": torch.ones_like(ids, dtype=torch.bool)},
                    },
                }
            )
        begin(direct)
        expected_outputs = [direct._forward(**batch) for batch in batches]
        expected_loss = sum(output.loss for output in expected_outputs)
        expected_loss.backward()

        monkeypatch.setattr(train_engine, "DEVICE", "cpu")
        monkeypatch.setattr(model_base, "DEVICE", "cpu")
        monkeypatch.setattr(model_base.dist, "all_reduce", lambda tensor, **kwargs: None)
        monkeypatch.setattr(model_base.dist, "get_world_size", lambda: 1)
        monkeypatch.setattr(train_engine, "ProberList", Mock())
        monkeypatch.setattr(train_engine, "OffloadManager", lambda: SimpleNamespace(clear_step=lambda: None))
        monkeypatch.setattr(through_engine, "forward", through_engine._forward)
        monkeypatch.setattr(through_engine, "pre_micro_batch_forward", lambda batches: {})
        begin(through_engine)
        engine = object.__new__(train_engine.TrainEngine)
        engine.model = through_engine
        engine.fsdp_cfg = SimpleNamespace(gradient_accumulation_no_sync=False)
        engine.intra_layer_micro_batch = 1
        engine._count = 1
        engine._maybe_precompute_float8_dynamic_scale_for_fsdp = lambda: None
        info = engine.train_step(batches)

        assert info["total_loss"] == pytest.approx(expected_loss.item())
        assert info["logs_info"]["reduced_llm_loss"] == pytest.approx(expected_loss.item())
        for key in ("ncp_lm_loss", "ncp_vq_loss", "ncp_hlm_loss"):
            assert info["logs_info"][f"reduced_{key}"] == pytest.approx(
                sum(output.extra_info[key].item() for output in expected_outputs)
            )
            assert all(not output.extra_info[key].requires_grad for output in expected_outputs)
        for a, b in zip(direct.parameters(), through_engine.parameters(), strict=True):
            assert (a.grad is None) == (b.grad is None)
            if a.grad is not None:
                torch.testing.assert_close(a.grad, b.grad, atol=1e-5, rtol=1e-4)

    @pytest.mark.parametrize(("second_lengths", "predictor_packed"), [([12, 12], True), ([6, 18], False)])
    def test_micro_batch_engine_matches_serial(self, tmp_path, monkeypatch, second_lengths, predictor_packed):
        monkeypatch.setattr(ce_loss, "DEVICE", "cpu")
        torch.manual_seed(47)
        model = small_model(tmp_path, monkeypatch).eval()
        reference = copy.deepcopy(model)
        contexts = [
            context(torch.randint(0, 32, (1, 24)), [12, 12]),
            context(torch.randint(0, 32, (1, 24)), second_lengths),
        ]
        losses = ncp_losses(contexts)
        batches = [{"seq_ctx": seq_ctx, "loss_ctx": loss} for seq_ctx, loss in zip(contexts, losses)]
        expected_outputs = [reference(**batch) for batch in batches]
        expected_loss = sum(output.loss for output in expected_outputs)
        expected_loss.backward()

        monkeypatch.setattr(train_engine, "DEVICE", "cpu")
        monkeypatch.setattr(model_base, "DEVICE", "cpu")
        monkeypatch.setattr(model_base.dist, "all_reduce", lambda tensor, **kwargs: None)
        monkeypatch.setattr(model_base.dist, "get_world_size", lambda: 1)
        monkeypatch.setattr(train_engine, "ProberList", Mock())
        monkeypatch.setattr(train_engine, "OffloadManager", lambda: SimpleNamespace(clear_step=lambda: None))
        monkeypatch.setattr(model, "pre_micro_batch_forward", lambda batches: {})
        captured = []
        original_post = model.post_micro_batch_forward

        def capture_post(outputs):
            captured.extend(outputs)
            return original_post(outputs)

        monkeypatch.setattr(model, "post_micro_batch_forward", capture_post)
        engine = object.__new__(train_engine.TrainEngine)
        engine.model = model
        engine.fsdp_cfg = SimpleNamespace(gradient_accumulation_no_sync=False)
        engine.intra_layer_micro_batch = 2
        engine._count = 1
        engine._maybe_precompute_float8_dynamic_scale_for_fsdp = lambda: None
        info = engine.train_step(batches)

        assert len(captured) == 1
        actual = captured[0]
        torch.testing.assert_close(actual.loss, expected_loss.detach(), atol=2e-6, rtol=2e-5)
        expected_counts = sum(output.tokens_per_expert_global for output in expected_outputs)
        assert actual.tokens_per_expert_global.shape == (model.config.num_hidden_layers, 4)
        assert torch.equal(actual.tokens_per_expert_global, expected_counts)
        assert info["total_loss"] == pytest.approx(expected_loss.item(), abs=2e-6, rel=2e-5)
        for key in ("ncp_lm_loss", "ncp_vq_loss", "ncp_hlm_loss"):
            assert info["logs_info"][f"reduced_{key}"] == pytest.approx(
                sum(output.extra_info[key].item() for output in expected_outputs), abs=2e-6, rel=2e-5
            )
        for (name, parameter), (other_name, expected) in zip(
            model.named_parameters(), reference.named_parameters(), strict=True
        ):
            assert name == other_name
            assert (parameter.grad is None) == (expected.grad is None), name
            if parameter.grad is not None:
                torch.testing.assert_close(parameter.grad, expected.grad, atol=2e-6, rtol=2e-5, msg=name)
        assert model.layers["0"].list_calls == 1
        assert model.layers["1"].list_calls == int(predictor_packed)
        assert model.layers["2"].list_calls == 1

    def test_variable_concepts_return_padded_router_observations(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ce_loss, "DEVICE", "cpu")
        torch.manual_seed(48)
        model = small_model(tmp_path, monkeypatch).eval()
        model.config.return_router_results = True
        contexts = [
            context(torch.randint(0, 32, (1, 16)), [12, 4]),
            context(torch.randint(0, 32, (1, 16)), [10, 6]),
        ]
        losses = ncp_losses(contexts)
        expected = [model._forward(seq_ctx, loss_ctx) for seq_ctx, loss_ctx in zip(contexts, losses, strict=True)]
        actual = model._micro_batch_forward(contexts, losses)

        for name in ("router_logits", "router_weights"):
            observations = getattr(actual, name)
            for key, actual_values in observations.items():
                assert actual_values.shape[:2] == (1, 2)
                for micro_batch, output in enumerate(expected):
                    expected_values = getattr(output, name)[key]
                    torch.testing.assert_close(
                        actual_values[0, micro_batch, : expected_values.shape[0]], expected_values
                    )
                    padding = actual_values[0, micro_batch, expected_values.shape[0] :]
                    assert padding.isnan().all()


@pytest.mark.parametrize("mode", ["sequence_parallel", "replay"])
def test_direct_forward_rejects_unsupported_sequence_contract(tmp_path, monkeypatch, mode):
    model = small_model(tmp_path, monkeypatch)
    ctx = context(torch.randint(0, 32, (1, 8)))
    if mode == "sequence_parallel":
        ctx.sequence_parallel_mesh = SimpleNamespace(size=lambda: 2)
    else:
        ctx.rollout_routed_experts = torch.zeros(8, 3, 2, dtype=torch.long)
    with pytest.raises(NotImplementedError):
        model._forward(ctx, None)


def test_ncp_config_roundtrip_and_token_rounding_guard(tmp_path):
    from xtuner.v1.module.moe_backend import SonicMoEBackendConfig
    from xtuner.v1.module.router.greedy import GreedyRouterConfig

    cfg = build_config(tmp_path, "n1").model_cfg
    restored = type(cfg).model_validate_json(cfg.model_dump_json())
    assert type(restored.linear_attention) is type(cfg.linear_attention)
    assert type(restored.router) is type(cfg.router)
    assert restored.layers_type == cfg.layers_type
    assert restored.model_dump() == cfg.model_dump()
    with pytest.raises(ValueError, match="token_rounding"):
        type(cfg)(
            **{
                **dict(cfg),
                "router": GreedyRouterConfig(scoring_func="softmax", norm_topk_prob=True, router_scaling_factor=1.0),
                "sonicmoe_cfg": SonicMoEBackendConfig(routing_mode="token_rounding"),
            }
        )
