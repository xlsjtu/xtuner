"""Real-update parity, masking, sampling and lifecycle for optional
diagnostics."""

import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

import xtuner.v1.utils.training_metrics as metrics
from xtuner.v1.utils.internal_metrics import InternalMetricsConfig, flatten_internal_metrics_for_logs
from xtuner.v1.utils.training_metrics import TrainingMetricsRecorder, capture_gradients, record, record_logits


class Block(nn.Module):
    def forward(self, x):
        x = torch.nn.functional.dropout(x, p=0.25, training=True).sin()
        record(self, "activation/block", x)
        return x


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(5, 4)
        self.block = Block()
        self.head = nn.Linear(4, 5)

    def forward(self, seq_ctx, loss_ctx):
        x = checkpoint(self.block, self.embedding(seq_ctx.ids), use_reentrant=False)
        logits = self.head(x)
        weights = (loss_ctx.loss_kwargs.shifted_labels != -100).float() * seq_ctx.mask
        weights /= weights.sum().clamp_min(1)
        record_logits(logits, weights, 0.01)
        return (logits.square().mean(-1) * weights).sum()


def contexts():
    return (
        SimpleNamespace(ids=torch.tensor([[0, 1, 2, 3]]), mask=torch.tensor([[True, False, True, True]])),
        SimpleNamespace(
            loss_kwargs=SimpleNamespace(shifted_labels=torch.tensor([[1, 2, -100, 4]])),
            loss_cfg=SimpleNamespace(ignore_idx=-100),
        ),
    )


def config(**kwargs):
    return InternalMetricsConfig(collection_mode="training", internal_metrics_interval=2, **kwargs)


def test_real_update_rng_gradient_parity_and_no_recompute_collection():
    torch.manual_seed(91)
    baseline = TinyLM()
    observed = copy.deepcopy(baseline)
    seq, loss_ctx = contexts()
    states = []
    for model, enabled in ((baseline, False), (observed, True)):
        torch.manual_seed(17)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.02)
        recorder = TrainingMetricsRecorder(config(), model) if enabled else None
        try:
            if recorder:
                with recorder.step(1, 10):
                    loss = model(seq, loss_ctx)
                    assert metrics._ACTIVE is None
                    forward_row = recorder.rows["activation/block/block"].clone()
                    loss.backward()
                    torch.testing.assert_close(recorder.rows["activation/block/block"], forward_row)
                    capture_gradients(model)
                    grad_norm = model.head.weight.grad.norm().item()
                    optimizer.step()
                    result = recorder.pop_metrics()["internal"]
                    assert result["grad/head.weight/norm"] == pytest.approx(grad_norm)
                    assert result["activation/block/block/mean"] == pytest.approx(forward_row[1].item() / 8)
                    assert any(key.startswith("logits/logsumexp") for key in result)
            else:
                loss = model(seq, loss_ctx)
                loss.backward()
                optimizer.step()
            states.append(
                (
                    copy.deepcopy(model.state_dict()),
                    [p.grad.clone() for p in model.parameters()],
                    torch.get_rng_state(),
                )
            )
        finally:
            if recorder:
                recorder.close()
    for left, right in zip(states[0][0].values(), states[1][0].values()):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    for left, right in zip(states[0][1], states[1][1]):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert torch.equal(states[0][2], states[1][2])
    assert metrics._STEP is metrics._ACTIVE is None


def test_sampling_disabled_and_exception_cleanup():
    model = TinyLM()
    recorder = TrainingMetricsRecorder(config(groups=("C",)), model)
    seq, loss_ctx = contexts()
    try:
        with recorder.step(3, 10):
            model(seq, loss_ctx)
            assert recorder.pop_metrics() == {}
            assert not recorder.rows
        with pytest.raises(RuntimeError, match="abort"):
            with recorder.step(2, 10):
                model(seq, loss_ctx)
                raise RuntimeError("abort")
        assert not recorder.rows and recorder.mask is None
        assert metrics._ACTIVE is metrics._STEP is None
        with recorder.step(10, 10):
            model(seq, loss_ctx)
            assert recorder.pop_metrics()["internal"]
    finally:
        recorder.close()
    assert not recorder.hooks


@pytest.mark.parametrize("failure", ["microbatch", "shape", "forward"])
def test_forward_failures_clear_masks_and_rows(failure):
    model = TinyLM()
    recorder = TrainingMetricsRecorder(config(groups=("C",)), model)
    seq, loss_ctx = contexts()
    if failure == "shape":
        seq.mask = seq.mask[:, :2]
    elif failure == "forward":
        seq.ids = torch.tensor([[999, 1, 2, 3]])
    try:
        with pytest.raises((ValueError, IndexError)):
            with recorder.step(1, 10):
                model([seq] if failure == "microbatch" else seq, loss_ctx)
        assert metrics._ACTIVE is metrics._STEP is None
        assert recorder.mask is None and not recorder.rows
    finally:
        recorder.close()


def test_ncp_parameter_only_and_default_compatibility():
    model = TinyLM()
    model.concept_chunk_merger = object()
    with pytest.raises(ValueError, match="NCP"):
        TrainingMetricsRecorder(config(groups=("C",)), model)
    recorder = TrainingMetricsRecorder(config(groups=("B",), stats=("norm",)), model)
    try:
        with recorder.step(1, 10):
            result = recorder.pop_metrics()
        assert any(k.startswith("internal/param/") for k in flatten_internal_metrics_for_logs(result))
    finally:
        recorder.close()
    assert InternalMetricsConfig().collection_mode == "replay"
    assert InternalMetricsConfig().internal_metrics_interval is None
    assert config(groups=()).internal_metrics_interval is None


def test_all_ignored_nonfinite_and_weighted_logits():
    model = TinyLM()
    recorder = TrainingMetricsRecorder(config(groups=("C", "H")), model)
    seq, loss_ctx = contexts()
    loss_ctx.loss_kwargs.shifted_labels.fill_(-100)
    try:
        with recorder.step(1, 10):
            model(seq, loss_ctx)
            result = recorder.pop_metrics()["internal"]
        assert result and all(value == 0 for value in result.values())
        with recorder.step(2, 10):
            recorder.add("probe", torch.tensor([3.0, float("nan"), float("inf"), -4.0]))
            result = recorder.pop_metrics()["internal"]
        assert result["probe/nonfinite_count"] == 2
        assert result["probe/norm"] == 5
    finally:
        recorder.close()


def test_engine_captures_synchronized_gradients_before_clipping():
    from xtuner.v1.engine.train_engine import TrainEngine

    model = nn.Linear(2, 1, bias=False)
    model.weight.grad = torch.tensor([[3.0, 4.0]])
    model.trainable_parameters = model.named_parameters

    def synchronize():
        model.weight.grad.mul_(2)

    def norm(grads, dtype):
        return torch.linalg.vector_norm(torch.stack([g.norm(dtype=dtype) for g in grads])), {"cpu": grads}

    model.scale_and_reduce_grad = synchronize
    model.cal_grad_norm = norm
    engine = object.__new__(TrainEngine)
    engine.model = model
    engine.optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    engine.optim_cfg = SimpleNamespace(max_grad_norm=1.0, fused_grad_clip=False)
    recorder = TrainingMetricsRecorder(config(groups=("B",), stats=("norm",)), model)
    try:
        with recorder.step(1, 1):
            total = engine.clip_grad_norm(do_clip=True)
            result = recorder.pop_metrics()["internal"]
        assert total.item() == pytest.approx(10.0)
        assert result["grad/weight/norm"] == pytest.approx(10.0)
        assert model.weight.grad.norm().item() == pytest.approx(1.0)
    finally:
        recorder.close()


@pytest.mark.parametrize("fail", [False, True])
def test_real_trainer_loop_includes_diagnostics_time_and_always_closes(monkeypatch, fail):
    import contextlib

    import xtuner.v1.train.trainer as trainer_module
    from xtuner.v1.train.trainer import Trainer

    trainer = object.__new__(Trainer)
    model = TinyLM()
    model.compile_cfg = False
    model.config = SimpleNamespace(ep_size=1)
    trainer._sp_size = 1
    trainer.loss_cfg = SimpleNamespace(mode="eager")
    clock = [0.0]
    observed = {}
    seq, loss_ctx = contexts()

    def train_step(_):
        model(seq, loss_ctx).backward()
        clock[0] += 2.0
        if fail:
            raise RuntimeError("training failed")
        return {"step_consumed_tokens": 4, "step_seqlen_tokens": 4}

    trainer._engine = SimpleNamespace(
        model=model,
        intra_layer_micro_batch=1,
        train_step=train_step,
        clip_grad_norm=lambda **_: torch.tensor(0.0),
        step_optimizer=lambda _: None,
    )
    recorder = trainer._maybe_init_model_metrics_recorder(config(groups=("B", "C")))
    assert isinstance(recorder, TrainingMetricsRecorder)
    trainer._metrics_recorder = recorder
    original_pop = recorder.pop_metrics

    def measured_pop(*args):
        # Represents diagnostic reduction/synchronization time, without a flaky sleep assertion.
        clock[0] += 3.0
        return original_pop(*args)

    monkeypatch.setattr(recorder, "pop_metrics", measured_pop)
    monkeypatch.setattr(trainer_module, "time", SimpleNamespace(time=lambda: clock[0]))
    monkeypatch.setattr(trainer_module, "DEVICE_MODULE", SimpleNamespace(reset_peak_memory_stats=lambda: None))
    monkeypatch.setattr(trainer_module.dist, "barrier", lambda: None)
    monkeypatch.setattr(trainer_module.ProberList, "set_step", lambda _: None)
    monkeypatch.setattr(trainer_module.ProberList, "after_step", lambda: None)
    trainer._async_hf_export = trainer._async_checkpoint = False
    trainer._cur_step = trainer._cur_epoch = 0
    trainer._total_step, trainer._total_epoch = 1, None
    trainer._local_total_consumed_tokens = 0
    trainer._data_iter = lambda: iter([object()])
    trainer._prepare_model_input = lambda _: []
    trainer._maybe_profiling = contextlib.nullcontext
    trainer.hooks_config = SimpleNamespace(get_hooks=lambda _: [])
    trainer._do_clip, trainer._grad_norm_dtype = False, torch.float32
    trainer._offload_optimizer_first_step = False
    trainer._compute_performance_metrics = lambda **kwargs: observed.update(kwargs) or {}
    trainer._log_step = lambda **kwargs: observed.update(kwargs)
    trainer._lr_scheduler = SimpleNamespace(step=lambda: None)
    trainer._maybe_check_health = trainer._maybe_save_hf = lambda: None
    trainer._maybe_save = lambda **_: False
    trainer._collect_update_garbage = lambda: None
    trainer._exp_tracker = SimpleNamespace(close=lambda: None)
    if fail:
        with pytest.raises(RuntimeError, match="training failed"):
            trainer.fit()
    else:
        trainer.fit()
        assert observed["step_time"] == 5.0
        assert trainer._train_time == 5.0
        assert observed["internal_metrics"]["internal"]
    assert not recorder.hooks and recorder._closed
    assert metrics._ACTIVE is metrics._STEP is None


@pytest.mark.parametrize(
    "attribute,value", [("_sp_size", 2), ("intra_layer_micro_batch", 2), ("ep_size", 2), ("expert_tp_size", 2)]
)
def test_trainer_rejects_unsupported_activation_layouts(attribute, value):
    from xtuner.v1.train.trainer import Trainer

    trainer = object.__new__(Trainer)
    trainer._sp_size = 1
    trainer.loss_cfg = SimpleNamespace(mode="eager")
    trainer._engine = SimpleNamespace(intra_layer_micro_batch=1, model=TinyLM())
    trainer._engine.model.config = SimpleNamespace(ep_size=1)
    owner = (
        trainer
        if attribute == "_sp_size"
        else (trainer._engine if attribute == "intra_layer_micro_batch" else trainer._engine.model.config)
    )
    setattr(owner, attribute, value)
    with pytest.raises(ValueError, match="diagnostics require"):
        trainer._maybe_init_model_metrics_recorder(config(groups=("C",)))
    recorder = trainer._maybe_init_model_metrics_recorder(config(groups=("B",)))
    assert isinstance(recorder, TrainingMetricsRecorder)
    recorder.close()


def test_gamma_attention_router_and_kda_groups_respect_valid_tokens():
    class FakeKDA(nn.Module):
        num_heads, head_dim, gate_lower_bound = 2, 2, -5.0

        def __init__(self):
            super().__init__()
            self.A_log = nn.Parameter(torch.zeros(2))
            self.dt_bias = nn.Parameter(torch.zeros(4))

        @staticmethod
        def _maybe_full(value):
            return value

    class InstrumentedLM(TinyLM):
        def __init__(self):
            super().__init__()
            self.kda = FakeKDA()
            self.norm = nn.Linear(4, 4, bias=False)
            self.norm.zero_centered = True
            self.norm.weight.data.zero_()
            self.router = nn.Identity()

        def forward(self, seq_ctx, loss_ctx):
            loss = super().forward(seq_ctx, loss_ctx)
            value = torch.arange(16.0).reshape(1, 4, 2, 2)
            metrics.record(self.block, "attention/query", value)
            metrics.record_sigmoid(self.block, "attention/output_gate_sigmoid", torch.zeros_like(value))
            metrics.record_kda(
                self.kda,
                value,
                value,
                value,
                torch.zeros_like(value),
                torch.full((1, 4, 2), 0.5),
                torch.zeros_like(value),
                value,
            )
            metrics.record_router(
                self.router,
                {
                    "logits": torch.zeros(4, 2),
                    "router_weights": torch.full((4, 2), 0.5),
                    "topk_ids": torch.tensor([[0], [1], [1], [1]]),
                },
            )
            return loss

    model = InstrumentedLM()
    recorder = TrainingMetricsRecorder(config(groups=("A", "D", "E", "F", "H")), model)
    try:
        with recorder.step(1, 1):
            model(*contexts())
            result = recorder.pop_metrics()["internal"]
        assert result["norm_gamma/norm.weight/mean"] == 0
        assert result["norm_gain/norm.weight/mean"] == 1
        assert not any(k.startswith("param/") for k in result)
        assert result["attention/query/block/mean"] == 7.5
        assert result["attention/output_gate_sigmoid/block/mean"] == 0.5
        assert result["kda/state_decay/kda/mean"] == -2.5
        assert result["kda/beta_sigmoid/head_00/kda/mean"] == 0.5
        assert result["kda/kda/A_log/head_00/norm"] == 0
        assert result["router/entropy/router/mean"] == 1
        assert result["router/router/expert_000/count"] == 1
        assert result["router/router/expert_001/count"] == 1
    finally:
        recorder.close()


@pytest.mark.parametrize("mode", ["eager", "chunk"])
@pytest.mark.parametrize("alpha", [0.0, 0.03])
@pytest.mark.parametrize("reduction", ["token", "sample", "square"])
def test_real_ce_logits_calibration_padding_and_gradient_parity(mode, alpha, reduction):
    from xtuner.v1.loss.ce_loss import CELossConfig, CELossKwargs, LMHeadLossContext

    class HeadModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.hidden = nn.Parameter(torch.randn(1, 7, 4))
            self.weight = nn.Parameter(torch.randn(8, 4))

        def forward(self, seq_ctx, loss_ctx):
            return loss_ctx(self.hidden, self.weight, valid_vocab_size=5)[0]

    torch.manual_seed(19)
    baseline = HeadModel()
    observed = copy.deepcopy(baseline)
    labels = torch.tensor([[-100, -100, -100, 1, 2, -100, 4]])
    seq = SimpleNamespace(mask=torch.ones_like(labels, dtype=torch.bool))
    loss_config = CELossConfig(mode=mode, chunk_size=3, logits_z_loss_alpha=alpha, loss_reduction=reduction)

    def context():
        return LMHeadLossContext.build_batches(
            [LMHeadLossContext(loss_config, CELossKwargs(shifted_labels=labels))],
            cu_seq_lens_list=[torch.tensor([0, 3, 7], dtype=torch.int32)],
        )[0]

    baseline_loss = baseline(seq, context())
    baseline_loss.backward()
    recorder = TrainingMetricsRecorder(config(groups=("H",)), observed)
    ctx = context()
    try:
        with recorder.step(1, 1):
            loss = observed(seq, ctx)
            forward_row = recorder.rows["logits/logsumexp"].clone()
            loss.backward()
            torch.testing.assert_close(recorder.rows["logits/logsumexp"], forward_row)
            result = recorder.pop_metrics()["internal"]
        logits = torch.nn.functional.linear(observed.hidden.detach(), observed.weight.detach())[..., :5]
        lse = logits.logsumexp(-1)
        weights = ctx.loss_kwargs.loss_weight
        assert forward_row[0].item() == pytest.approx(weights.sum().item())
        expected_lse = (lse * weights).sum().item() / weights.sum().item()
        expected_z = (lse.square() * weights).sum().item() / weights.sum().item()
        assert result["logits/logsumexp/mean"] == pytest.approx(expected_lse)
        assert result["logits/z_loss_raw/mean"] == pytest.approx(expected_z)
        assert result["logits/z_loss_scaled/mean"] == pytest.approx(alpha * expected_z)
        torch.testing.assert_close(loss, baseline_loss)
        torch.testing.assert_close(observed.hidden.grad, baseline.hidden.grad)
        torch.testing.assert_close(observed.weight.grad, baseline.weight.grad)
    finally:
        recorder.close()
