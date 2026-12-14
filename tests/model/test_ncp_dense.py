# Copyright (c) OpenMMLab. All rights reserved.
"""Independent dense NCP equations and legacy checkpoint isolation."""

import math
import os
from copy import deepcopy

import pytest
import torch
import torch.nn.functional as F
from pydantic import ValidationError
from torch import nn

from xtuner.v1.config import FSDPConfig, GenerateConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss import CELossConfig, LMHeadLossContext, ce_loss
from xtuner.v1.loss.ce_loss import CELossKwargs
from xtuner.v1.model import get_model_config
from xtuner.v1.model.dense.conceptlm_qwen35_2b import ConceptLMQwen35, ConceptLMQwen35Config
from xtuner.v1.model.dense.ncp_qwen35_dense import NCPQwen35Dense, NCPQwen35DenseConfig
from xtuner.v1.module.mtp import MTPConfig
from xtuner.v1.utils.init_weight import default_init_weights


def config(**overrides):
    values = dict(
        hidden_size=8,
        vocab_size=13,
        intermediate_size=16,
        concept_encoder_layers=1,
        concept_predictor_layers=1,
        concept_decoder_layers=1,
        concept_chunk_size=2,
        concept_num_codebooks=2,
        concept_codebook_size=4,
        rms_norm_type="default",
        compile_cfg=False,
        lm_loss_cfg=CELossConfig(mode="eager"),
    )
    values.update(overrides)
    return NCPQwen35DenseConfig(**values)


class EagerLayer(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.proj = nn.Linear(hidden, hidden)

    def forward(self, hidden, *, position_embeddings, seq_ctx, mudd_streams=None):
        return hidden + torch.tanh(self.proj(hidden) + 0.01 * position_embeddings[0])


class EagerRope(nn.Module):
    def forward(self, hidden, positions):
        return positions.unsqueeze(-1).to(hidden), positions.unsqueeze(-1).to(hidden)


class EagerDense(NCPQwen35Dense):
    @staticmethod
    def _build_stack(config, num_layers):
        return nn.ModuleDict({str(i): EagerLayer(config.hidden_size) for i in range(num_layers)})

    def build_rotary_embedding(self, config):
        return EagerRope()

    def __init__(self, cfg):
        super().__init__(cfg)
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self._init_load_spec()


@pytest.fixture
def model_factory(monkeypatch):
    monkeypatch.setattr(torch.cuda, "Stream", lambda *args, **kwargs: None)
    monkeypatch.setattr(ce_loss, "DEVICE", "cpu")

    def build(**overrides):
        torch.manual_seed(21)
        return EagerDense(config(**overrides))

    return build


def sequence(hidden, lengths=(4, 4), offset=0):
    boundaries = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    return SequenceContext(
        input_ids=None,
        inputs_embeds=hidden,
        cu_seq_lens_q=boundaries,
        cu_seq_lens_k=boundaries,
        max_length_q=max(lengths),
        max_length_k=max(lengths),
        position_ids=torch.cat([torch.arange(n) + offset for n in lengths]).unsqueeze(0),
        device=hidden.device,
    )


def rms(value, weight=None, eps=1e-6):
    value = value * (value.square().mean(-1, keepdim=True) + eps).rsqrt()
    return value if weight is None else value * weight


def reference(model, hidden, labels, denominator, offset=0):
    """Direct equations, without concept/quantizer/loss helper calls."""
    cfg = model.config
    positions = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]]) + offset

    def tower(stack, value, positions):
        for layer in stack.values():
            value = value + torch.tanh(
                F.linear(value, layer.proj.weight, layer.proj.bias) + 0.01 * positions[..., None]
            )
        return value

    enc = tower(model.encoder_layers, hidden, positions)
    chunks = enc.reshape(1, 4, 2, 8)
    if cfg.concept_chunk_merge_method == "first":
        concepts = chunks[:, :, 0]
    elif cfg.concept_chunk_merge_method == "last":
        concepts = chunks[:, :, -1]
    else:
        concepts = chunks.mean(2)
    target = rms(concepts, eps=cfg.rms_norm_eps)
    vq_input = rms(concepts.detach(), eps=cfg.rms_norm_eps)
    valid = labels.reshape(1, 4, 2).ne(-100).any(-1)
    quantized, decoded = [], []
    pred_hidden = tower(model.predictor_layers, concepts, positions[:, ::2] // 2)
    for i, (book, head) in enumerate(zip(model.concept_quantizer.codebook, model.prediction_heads, strict=True)):
        value = vq_input[..., i * 4 : (i + 1) * 4]
        ids = (value.unsqueeze(-2) - book).square().sum(-1).argmin(-1)
        quantized.append(book[ids])
        logits = F.linear(pred_hidden, head.weight, head.bias)
        if cfg.concept_merge_mode == "softmax":
            logits = logits.softmax(-1)
        elif cfg.concept_merge_mode == "hard_top1":
            logits = F.one_hot(logits.argmax(-1), cfg.concept_codebook_size).to(logits)
        decoded.append(logits @ book)
    quantized, predicted = torch.cat(quantized, -1), torch.cat(decoded, -1)
    docs = []
    for doc in predicted.split(2, 1):
        repeated = doc.repeat_interleave(2, 1)
        if cfg.concept_shift_feature:
            repeated = torch.cat([torch.zeros_like(repeated[:, :1]), repeated[:, :-1]], 1)
        docs.append(repeated)
    fusion = rms(enc, model.decoder_fusion_encoder_norm.weight, cfg.rms_norm_eps) + (
        model.decoder_fusion_repeated_alpha
        * rms(torch.cat(docs, 1), model.decoder_fusion_repeated_norm.weight, cfg.rms_norm_eps)
    )
    dec = tower(model.decoder_layers, fusion, positions)
    logits = F.linear(rms(dec, model.norm.weight, cfg.rms_norm_eps), model.lm_head.weight)
    ce = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="sum", ignore_index=-100) / denominator
    vq = (quantized - vq_input.detach()).square().mean(-1) + cfg.concept_commitment_cost * (
        quantized.detach() - vq_input
    ).square().mean(-1)
    successor = target[:, [1, 3]]
    if cfg.concept_detach_hlm_target:
        successor = successor.detach()
    hlm = (rms(predicted[:, [0, 2]], eps=cfg.rms_norm_eps) - successor).square().mean(-1)
    loss = (
        ce
        + 2
        * (cfg.concept_vq_loss_weight * vq[valid].sum() + cfg.concept_hlm_loss_weight * hlm[valid[:, [1, 3]]].sum())
        / denominator
    )
    return loss, fusion


@pytest.mark.parametrize("mode", ["raw_logits", "softmax", "hard_top1"])
@pytest.mark.parametrize("method", ["meanpooling", "first", "last"])
@pytest.mark.parametrize("detach", [True, False])
@pytest.mark.parametrize("all_pad", [False, True])
def test_equations_and_every_gradient(model_factory, mode, method, detach, all_pad):
    model = model_factory(concept_merge_mode=mode, concept_chunk_merge_method=method, concept_detach_hlm_target=detach)
    other = deepcopy(model)
    actual_input = torch.randn(1, 8, 8, requires_grad=True)
    reference_input = actual_input.detach().clone().requires_grad_()
    labels = torch.tensor([[1, 2, -100, -100, 5, 6, 7, -100]])
    if all_pad:
        labels[:] = -100
    denominator = max(int(labels.ne(-100).sum()), 1) * 3
    lm = LMHeadLossContext(model.config.lm_loss_cfg, CELossKwargs(shifted_labels=labels))
    # Simulate a calibrated global accumulation denominator larger than this sequence.
    lm.loss_kwargs.loss_weight = labels.ne(-100).float() / denominator
    actual, intermediate = model(sequence(actual_input, offset=4), dict(lm=lm), return_intermediates=True)
    expected, fusion = reference(other, reference_input, labels, denominator, offset=4)
    torch.testing.assert_close(actual.loss, expected)
    torch.testing.assert_close(intermediate["decoder_input"], fusion)
    actual.loss.backward()
    expected.backward()
    torch.testing.assert_close(actual_input.grad, reference_input.grad, atol=2e-6, rtol=2e-5)
    for (name, p), (other_name, q) in zip(model.named_parameters(), other.named_parameters(), strict=True):
        assert name == other_name
        if p.grad is None or q.grad is None:
            assert p.grad is None and q.grad is None, name
        else:
            torch.testing.assert_close(p.grad, q.grad, atol=2e-6, rtol=2e-5, msg=name)


def test_config_and_checkpoint_are_distinct(model_factory):
    cfg = config()
    restored = NCPQwen35DenseConfig.model_validate_json(cfg.model_dump_json())
    assert restored.model_dump(round_trip=True) == cfg.model_dump(round_trip=True)
    assert isinstance(get_model_config("ncp-qwen35-dense"), NCPQwen35DenseConfig)
    assert type(ConceptLMQwen35Config()) is ConceptLMQwen35Config
    model = model_factory()
    keys = set(model.state_dict())
    assert "concept_vq_input_norm.weight" not in keys
    assert "concept_vq_pred_norm.weight" not in keys
    assert {
        "decoder_fusion_encoder_norm.weight",
        "decoder_fusion_repeated_norm.weight",
        "decoder_fusion_repeated_alpha",
    } <= keys
    other = model_factory()
    other.load_state_dict(model.state_dict(), strict=True)
    legacy = {key: value for key, value in model.state_dict().items() if not key.startswith("decoder_fusion_")}
    legacy["concept_vq_input_norm.weight"] = torch.ones(8)
    legacy["concept_vq_pred_norm.weight"] = torch.ones(8)
    with pytest.raises(RuntimeError, match="Missing key"):
        model.load_state_dict(legacy, strict=True)
    with torch.no_grad():
        model.decoder_fusion_repeated_alpha.zero_()
    assert model.init_extra_weights() == {"decoder_fusion_repeated_alpha"}
    torch.testing.assert_close(model.decoder_fusion_repeated_alpha, torch.ones(1))
    assert keys == set(model.load_spec_mapping)


def test_strict_boundary_and_loss_reduction(model_factory):
    model = model_factory()
    with pytest.raises(ValueError, match="divisible"):
        model(sequence(torch.randn(1, 8, 8), lengths=(3, 5)))
    with pytest.raises(ValidationError, match="token loss reduction"):
        config(lm_loss_cfg=CELossConfig(loss_reduction="sample"))
    # Unlabeled inference retains the scalar dense output and intermediate API.
    model.eval()
    result, intermediates = model(sequence(torch.randn(1, 8, 8)), return_intermediates=True)
    assert result.loss is None
    assert "predictor_layer0" in intermediates
    assert ConceptLMQwen35.forward is not NCPQwen35Dense.forward


def test_initialization_covers_fusion_and_codebooks(model_factory):
    model = model_factory()
    names = default_init_weights(model)
    assert names == set(dict(model.named_parameters()))
    torch.testing.assert_close(model.decoder_fusion_encoder_norm.weight, torch.ones(8))
    torch.testing.assert_close(model.decoder_fusion_repeated_norm.weight, torch.ones(8))
    torch.testing.assert_close(model.decoder_fusion_repeated_alpha, torch.ones(1))


def test_unsupported_interfaces_fail_before_loading(model_factory):
    model = model_factory()
    with pytest.raises(ValidationError):
        config(compile_cfg=True)
    with pytest.raises(ValidationError, match="MTP"):
        config(mtp_config=MTPConfig())
    with pytest.raises(TypeError, match="one packed"):
        model([sequence(torch.randn(1, 8, 8))])
    with pytest.raises(ValidationError, match="generation"):
        config(generate_config=GenerateConfig())
    for kwargs in [dict(tp_size=2), dict(ep_size=2), dict(torch_compile=True)]:
        with pytest.raises(ValueError):
            model.fully_shard(FSDPConfig(**kwargs))
    for method in [
        model.from_hf,
        model.set_hf,
        model.save_hf,
        model.async_save_hf,
        config().from_hf,
        config().save_hf,
    ]:
        with pytest.raises(NotImplementedError, match="HuggingFace"):
            method("unused")
    with pytest.raises(NotImplementedError, match="generation"):
        model.generate()


def test_sharding_units_leave_fusion_on_root(model_factory, monkeypatch):
    from xtuner.v1.model.base import BaseModel

    model = model_factory()
    units = []

    def mesh(cfg):
        model.fsdp_mesh = object()

    def shard(self, mesh, mp_policy, reshard_after_forward, offload_policy, module=None):
        units.append(self if module is None else module)

    monkeypatch.setattr(model, "_init_device_mesh", mesh)
    monkeypatch.setattr(model, "_to_empty_meta", lambda: None)
    monkeypatch.setattr(BaseModel, "_fully_shard", shard)
    model.fully_shard(FSDPConfig(torch_compile=False, recompute_ratio=0.0))
    assert units[-1] is model
    assert len(units) == 8
    assert len({id(unit) for unit in units}) == len(units)
    for norm in [model.concept_vq_input_norm, model.concept_vq_pred_norm, model.concept_vq_target_norm]:
        assert all(unit is not norm for unit in units)
    child_ids = {id(param) for unit in units[:-1] for param in unit.parameters()}
    root_owned = {name for name, param in model.named_parameters() if id(param) not in child_ids}
    assert {
        "decoder_fusion_encoder_norm.weight",
        "decoder_fusion_repeated_norm.weight",
        "decoder_fusion_repeated_alpha",
    } <= root_owned


def test_activation_diagnostics_rejected_but_parameter_diagnostics_work(model_factory):
    from xtuner.v1.utils.internal_metrics import InternalMetricsConfig
    from xtuner.v1.utils.training_metrics import TrainingMetricsRecorder

    model = model_factory()
    with pytest.raises(ValueError, match="NCP"):
        TrainingMetricsRecorder(InternalMetricsConfig(collection_mode="training", groups=("C",)), model)
    recorder = TrainingMetricsRecorder(
        InternalMetricsConfig(
            collection_mode="training", internal_metrics_interval=1, groups=("A", "B"), stats=("norm",)
        ),
        model,
    )
    try:
        with recorder.step(1, 1):
            metrics = recorder.pop_metrics()
        assert metrics
    finally:
        recorder.close()
    assert recorder._closed


def test_gdn_precision_patterns_follow_new_checkpoint_names(model_factory):
    model = model_factory()
    for tower in ("encoder", "predictor", "decoder"):
        for parameter in ("norm.weight", "A_log", "dt_bias"):
            name = f"{tower}_layers.0.self_attn.{parameter}"
            assert model._get_save_dtype(name, torch.bfloat16) == torch.float32
    assert model._get_save_dtype("decoder_fusion_encoder_norm.weight", torch.bfloat16) == torch.bfloat16


def test_real_batch_context_factory_calibrates_accumulation(model_factory):
    model = model_factory()
    other = deepcopy(model)
    inputs = [torch.randn(1, 8, 8, requires_grad=True) for _ in range(2)]
    references = [value.detach().clone().requires_grad_() for value in inputs]
    labels = [torch.tensor([[1, 2, 3, 4, 5, 6, 7, -100]]), torch.tensor([[-100, -100, 3, 4, 5, 6, 7, -100]])]
    sequences = [sequence(value) for value in inputs]
    contexts = model.build_loss_ctx_batch(
        [dict(seq_ctx=ctx, shifted_labels=target) for ctx, target in zip(sequences, labels, strict=True)]
    )
    denominator = sum(int(label.ne(-100).sum()) for label in labels)
    losses = []
    expected = []
    for ctx, loss_ctx, value, target in zip(sequences, contexts, references, labels, strict=True):
        assert isinstance(loss_ctx["lm"], LMHeadLossContext)
        torch.testing.assert_close(loss_ctx["lm"].loss_kwargs.loss_weight, target.ne(-100).float() / denominator)
        losses.append(model(ctx, loss_ctx).loss)
        expected.append(reference(other, value, target, denominator)[0])
    actual_loss, expected_loss = sum(losses), sum(expected)
    torch.testing.assert_close(actual_loss, expected_loss)
    actual_loss.backward()
    expected_loss.backward()
    for value, expected_value in zip(inputs, references, strict=True):
        torch.testing.assert_close(value.grad, expected_value.grad, atol=2e-6, rtol=2e-5)
    for (name, param), (_, other_param) in zip(model.named_parameters(), other.named_parameters(), strict=True):
        if param.grad is None or other_param.grad is None:
            assert param.grad is None and other_param.grad is None, name
        else:
            torch.testing.assert_close(param.grad, other_param.grad, atol=2e-6, rtol=2e-5, msg=name)


def _real_dense_gdn_dcp_worker(rank, rendezvous, checkpoint_dir, world_size):
    from datetime import timedelta
    from pathlib import Path

    import torch.distributed as dist
    from torch.distributed.tensor import DTensor

    from xtuner.v1.config import AdamWConfig
    from xtuner.v1.engine.train_engine import TrainEngine
    from xtuner.v1.module.attention import GatedDeltaNetConfig, MHAConfig
    from xtuner.v1.module.rope import RopeParametersConfig

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", init_method=rendezvous, rank=rank, world_size=world_size, timeout=timedelta(seconds=600)
    )
    try:
        cfg = config(
            num_hidden_layers=12,
            concept_encoder_layers=4,
            concept_predictor_layers=4,
            concept_decoder_layers=4,
            hidden_size=128,
            intermediate_size=256,
            concept_num_codebooks=4,
            concept_codebook_size=16,
            attention=MHAConfig(num_attention_heads=2, num_key_value_heads=1, head_dim=64),
            linear_attention=GatedDeltaNetConfig(
                num_value_heads=2,
                num_key_heads=2,
                key_head_dim=64,
                value_head_dim=64,
                conv_kernel_dim=4,
                hidden_act="silu",
                rms_norm_eps=1e-6,
            ),
            rope_parameters_cfg=RopeParametersConfig(rope_type="default"),
        )
        fsdp = FSDPConfig(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32, recompute_ratio=0, torch_compile=False
        )
        optimizer = AdamWConfig(lr=0.003, weight_decay=0.01)

        def build(model_cfg):
            torch.manual_seed(123)
            engine = TrainEngine(model_cfg, optimizer, fsdp)
            engine.init_model_weights()
            assert type(engine.model.config) is NCPQwen35DenseConfig
            for name, parameter in engine.model.named_parameters():
                assert isinstance(parameter, DTensor), name
                assert torch.isfinite(parameter.to_local()).all(), name
                if name.endswith(("A_log", "dt_bias", "self_attn.norm.weight")):
                    assert parameter.dtype == torch.float32, name
            torch.testing.assert_close(
                engine.model.decoder_fusion_repeated_alpha.full_tensor(), torch.ones(1, device="cuda")
            )
            return engine

        def update(engine, step):
            # Two separately forwarded microbatches exercise the real accumulation
            # calibration without advertising unsupported list-forward/ILMB behavior.
            torch.manual_seed(57 + rank + step)
            ids = [torch.randint(0, cfg.vocab_size, (1, 17), device="cuda") for _ in range(2)]
            labels = [item[:, 1:].clone() for item in ids]
            labels[0][:, : rank % 4] = -100
            sequences = [SequenceContext.from_input_ids((item[:, :-1],), device="cuda") for item in ids]
            losses = engine.model.build_loss_ctx_batch(
                [dict(seq_ctx=ctx, shifted_labels=target) for ctx, target in zip(sequences, labels, strict=True)]
            )
            batches = [dict(seq_ctx=ctx, loss_ctx=loss) for ctx, loss in zip(sequences, losses, strict=True)]
            before = engine.model.concept_quantizer.codebook[0].to_local().detach().clone()
            result = engine.train_step(batches)
            assert math.isfinite(result["total_loss"])
            for name, parameter in engine.model.named_parameters():
                assert parameter.grad is not None, name
                assert torch.isfinite(parameter.grad.to_local()).all(), name
            norm = engine.clip_grad_norm()
            assert torch.isfinite(norm)
            engine.step_optimizer(norm)
            changed = torch.tensor(
                not torch.equal(before, engine.model.concept_quantizer.codebook[0].to_local()),
                device="cuda",
                dtype=torch.int32,
            )
            dist.all_reduce(changed)
            assert changed.item() > 0, "The real dense optimizer step must update the codebook"
            print(f"Dense NCP real GDN/MHA engine rank={rank} step={step} loss={result['total_loss']}")
            return result["total_loss"]

        def assert_equal(source, restored, *, rtol=0.0, atol=0.0):
            for (name, parameter), (other_name, other) in zip(
                source.model.named_parameters(), restored.model.named_parameters(), strict=True
            ):
                assert name == other_name
                assert parameter.placements == other.placements, name
                assert parameter.device_mesh == other.device_mesh, name
                torch.testing.assert_close(parameter.to_local(), other.to_local(), rtol=rtol, atol=atol)
                saved_state = source.optimizer.state[parameter]
                restored_state = restored.optimizer.state[other]
                assert saved_state.keys() == restored_state.keys(), name
                for key, value in saved_state.items():
                    other_value = restored_state[key]
                    if isinstance(value, torch.Tensor):
                        local = value.to_local() if isinstance(value, DTensor) else value
                        other_local = other_value.to_local() if isinstance(other_value, DTensor) else other_value
                        torch.testing.assert_close(local, other_local, rtol=rtol, atol=atol, msg=f"{name}.{key}")
                        if key in ("exp_avg", "exp_avg_sq"):
                            assert value.dtype == torch.float32
                    else:
                        assert value == other_value, (name, key)

        source = build(cfg)
        update(source, 0)
        source.save_dcp(Path(checkpoint_dir))
        restored_cfg = NCPQwen35DenseConfig.model_validate_json(cfg.model_dump_json())
        assert type(restored_cfg.linear_attention) is type(cfg.linear_attention)
        assert type(restored_cfg.attention) is type(cfg.attention)
        assert restored_cfg.model_dump(round_trip=True) == cfg.model_dump(round_trip=True)
        restored = build(restored_cfg)
        restored.load_dcp(Path(checkpoint_dir))
        assert_equal(source, restored)
        source_loss = update(source, 1)
        restored_loss = update(restored, 1)
        torch.testing.assert_close(source_loss, restored_loss, rtol=0.04, atol=0.005)
        assert_equal(source, restored, rtol=0.04, atol=0.005)
        print(f"Dense NCP GDN/MHA AdamW DCP rank={rank}: exact restore and BF16 next-update contract passed")
    finally:
        dist.destroy_process_group()


NCP_TEST_WORLD_SIZE = int(os.environ.get("NCP_TEST_WORLD_SIZE", "2"))


@pytest.mark.skipif(
    torch.cuda.device_count() < NCP_TEST_WORLD_SIZE, reason="NCP_TEST_WORLD_SIZE CUDA GPUs are required"
)
def test_real_dense_gdn_engine_dcp_next_update(tmp_path, monkeypatch):
    """Qualify actual dense hybrid towers, initialization, optimizer and
    DCP."""
    assert NCP_TEST_WORLD_SIZE >= 2
    monkeypatch.setenv("XTUNER_DETERMINISTIC", "true")
    torch.multiprocessing.spawn(
        _real_dense_gdn_dcp_worker,
        args=(
            (tmp_path / "dense-gdn-rendezvous").as_uri(),
            str(tmp_path / "dense-gdn-checkpoint"),
            NCP_TEST_WORLD_SIZE,
        ),
        nprocs=NCP_TEST_WORLD_SIZE,
        join=True,
    )
