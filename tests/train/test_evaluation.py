import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn import functional as F

from xtuner.v1.datasets.config import DataloaderConfig
from xtuner.v1.model.base import ModelOutputs
from xtuner.v1.model.moe.moe import MoEModelOutputs
from xtuner.v1.train.evaluation import EvaluationConfig, evaluate
from xtuner.v1.utils.rng import capture_rng_state, restore_rng_state


LABELS = [
    torch.tensor([[0, 1, 0, -100]]),
    torch.tensor([[1, -100, -100, -100]]),
    torch.full((1, 4), -100),
    torch.tensor([[0, 0, -100, -100]]),
    torch.full((1, 4), -100),
    torch.full((1, 4), -100),
]
LOGITS = torch.tensor([[[2.0, -1.0], [-0.5, 0.2], [0.3, 0.9], [1.0, 0.0]]])


class EvalLoaderConfig(DataloaderConfig):
    def build(self, tokenizer, dp_mesh, **kwargs):
        assert kwargs["micro_batch_size"] == 1 and kwargs["shuffle"] is False
        assert self.round_up is False
        # DataLoader initialization itself must not alter training RNG.
        torch.rand(3)
        random.random()
        np.random.rand()
        rank, size = dp_mesh.get_local_rank(), dp_mesh.size()

        class Loader:
            dataset = LABELS

            def __iter__(self):
                for labels in LABELS[rank::size]:
                    yield [{"shifted_labels": labels}]

        return Loader()


class EvalModel(torch.nn.Module):
    compile_cfg = None

    def __init__(self, *, z_loss=False, fail=False):
        super().__init__()
        self.child = torch.nn.Dropout()
        self.child.eval()  # A mixed module mode must survive evaluation.
        self.config = SimpleNamespace(ep_size=1, expert_tp_size=1)
        self.z_loss, self.fail = z_loss, fail

    def forward(self, *, seq_ctx, loss_ctx):
        assert not self.training and not self.child.training
        assert not torch.is_grad_enabled()
        random.random()
        np.random.rand()
        torch.rand(1)
        if self.fail:
            raise RuntimeError("forward failed")
        labels = seq_ctx.flatten()
        stats = torch.stack((F.cross_entropy(LOGITS.flatten(0, 1), labels, reduction="sum"), (labels != -100).sum()))
        local_sum = stats[0].clone()
        if dist.is_initialized():
            dist.all_reduce(stats)
        ce = stats[0] / stats[1]
        return ModelOutputs(
            # Include a non-CE objective to enforce the composite-model contract.
            loss=ce + 0.5,
            extra_info={"reduced_ce_loss": ce} if self.z_loss else {"local_base_loss": local_sum / stats[1]},
        )


class Writer:
    def __init__(self):
        self.rows = []

    def add_scalars(self, **kwargs):
        self.rows.append(kwargs)


def make_trainer(tmp_path, *, rank=0, world=1, z_loss=False, fail=False):
    mesh = SimpleNamespace(size=lambda: world, get_local_rank=lambda: rank)
    tmp_path.mkdir(exist_ok=True, parents=True)
    return SimpleNamespace(
        _engine=SimpleNamespace(model=EvalModel(z_loss=z_loss, fail=fail)),
        data_mesh={"dp": mesh},
        world_size=world,
        rank=rank,
        tokenizer=None,
        _seed=1234,
        _prepare_model_input=lambda batch: [{"seq_ctx": batch[0]["shifted_labels"], "loss_ctx": {}}],
        loss_cfg=SimpleNamespace(logits_z_loss_alpha=1e-5 if z_loss else 0, loss_reduction="token", ignore_idx=-100),
        exp_dir=tmp_path,
        cur_step=1000,
        _exp_tracker=Writer(),
        logger=SimpleNamespace(info=lambda _: None),
    )


def config(expected=6):
    return EvaluationConfig(dataloader_cfg=EvalLoaderConfig(pack_level="none"), expected_tokens=expected)


def draws():
    return random.random(), np.random.rand(), torch.rand(3)


def assert_draws_equal(actual, expected):
    assert actual[:2] == expected[:2]
    torch.testing.assert_close(actual[2], expected[2], rtol=0, atol=0)


@pytest.mark.parametrize("z_loss", [False, True])
def test_weighted_ce_ignores_padding_and_preserves_rng_and_modes(tmp_path, z_loss):
    trainer = make_trainer(tmp_path, z_loss=z_loss)
    state = capture_rng_state()
    expected_rng = draws()
    restore_rng_state(state)
    result = evaluate(trainer, config())
    assert_draws_equal(draws(), expected_rng)
    expected = sum(F.cross_entropy(LOGITS.flatten(0, 1), row.flatten(), reduction="sum") for row in LABELS) / 6
    assert result["token_ce"] == pytest.approx(float(expected), rel=1e-6)
    assert result["tokens"] == 6 and result["samples"] == 6
    assert trainer._engine.model.training is True
    assert trainer._engine.model.child.training is False
    assert trainer._exp_tracker.rows[0]["global_step"] == 1000
    assert json.loads((tmp_path / "evaluations/step_000001000.json").read_text()) == result


@pytest.mark.parametrize("forward_failure", [False, True])
def test_failure_restores_rng_modes_and_does_not_publish_metrics(tmp_path, forward_failure):
    trainer = make_trainer(tmp_path, fail=forward_failure)
    state = capture_rng_state()
    expected_rng = draws()
    restore_rng_state(state)
    with pytest.raises((RuntimeError, ValueError), match="forward failed|coverage mismatch"):
        evaluate(trainer, config(expected=7))
    assert_draws_equal(draws(), expected_rng)
    assert trainer._engine.model.training and not trainer._engine.model.child.training
    assert trainer._exp_tracker.rows == []


def _distributed_eval(rank, rendezvous, output, z_loss):
    from pathlib import Path

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    try:
        trainer = make_trainer(Path(output), rank=rank, world=2, z_loss=z_loss)
        result = evaluate(trainer, config())
        Path(output, f"rank_{rank}.json").write_text(json.dumps(result))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("z_loss", [False, True])
def test_two_ranks_with_unequal_valid_targets_do_not_average_rank_means(tmp_path, z_loss):
    mp.spawn(_distributed_eval, args=(str(tmp_path / "rendezvous"), str(tmp_path / "out"), z_loss), nprocs=2)
    results = [json.loads((tmp_path / "out" / f"rank_{rank}.json").read_text()) for rank in range(2)]
    expected = sum(F.cross_entropy(LOGITS.flatten(0, 1), row.flatten(), reduction="sum") for row in LABELS) / 6
    assert results[0] == results[1]
    assert results[0]["token_ce"] == pytest.approx(float(expected), rel=1e-6)
    assert results[0]["tokens"] == 6


@pytest.mark.parametrize("mode", ["eager", "chunk"])
@pytest.mark.parametrize("accumulate", [False, True])
@pytest.mark.parametrize("alpha", [0.0, 0.03])
def test_native_ce_evaluation_preserves_existing_parameter_gradients(tmp_path, mode, accumulate, alpha, monkeypatch):
    from xtuner.v1.loss.ce_loss import CELossConfig, CELossKwargs, LMHeadLossContext

    monkeypatch.setenv("XTUNER_CHUNK_GRAD_ACCUMULATION", str(accumulate).lower())
    trainer = make_trainer(tmp_path, z_loss=True)
    loss_config = CELossConfig(mode=mode, chunk_size=2, logits_z_loss_alpha=alpha)

    class NativeModel(EvalModel):
        def __init__(self):
            super().__init__(z_loss=True)
            self.weight = torch.nn.Parameter(torch.eye(2))
            self.weight.grad = torch.full_like(self.weight, 0.25)

        def forward(self, *, seq_ctx, loss_ctx):
            context = LMHeadLossContext(loss_config, CELossKwargs(shifted_labels=seq_ctx))
            context = LMHeadLossContext.build_batches([context], cu_seq_lens_list=[torch.tensor([0, 4])])[0]
            loss, (_, extra) = context(LOGITS, self.weight)
            return MoEModelOutputs(loss=loss + 0.75, extra_info=extra, tokens_per_expert_global=torch.zeros(2))

    model = NativeModel()
    trainer._engine.model = model
    trainer.loss_cfg = loss_config
    before = model.weight.grad.clone()
    result = evaluate(trainer, config())
    expected = sum(F.cross_entropy(LOGITS.flatten(0, 1), row.flatten(), reduction="sum") for row in LABELS) / 6
    assert result["token_ce"] == pytest.approx(float(expected), rel=1e-6)
    torch.testing.assert_close(model.weight.grad, before, rtol=0, atol=0)
    torch.testing.assert_close(model.weight, torch.eye(2), rtol=0, atol=0)


def test_non_token_loss_is_not_misreported_as_token_ce(tmp_path):
    trainer = make_trainer(tmp_path)
    trainer.loss_cfg.loss_reduction = "sample"
    with pytest.raises(ValueError, match="loss_reduction"):
        evaluate(trainer, config())


def test_explicit_milestones_preserve_fractional_ladder_cadence():
    cfg = config().model_copy(update={"interval": None, "steps": (2, 3, 5, 6, 8, 9, 11, 12, 14, 15)})
    assert [step for step in range(1, 16) if cfg.is_due(step, 15)] == list(cfg.steps)
    assert config().is_due(16465, 16465)
    assert not config().is_due(16464, 16465)


@pytest.mark.parametrize(
    "step,snapshot,due", [(7, False, True), (7, True, False), (6, False, False), (10, False, True)]
)
def test_checkpoint_milestone_adds_a_pre_decay_save(monkeypatch, step, snapshot, due):
    from xtuner.v1.train.trainer import Trainer

    trainer = object.__new__(Trainer)
    trainer._cur_step, trainer._total_step, trainer._cur_epoch = step, 10, 1
    trainer._checkpoint_interval = -1
    trainer._snapshot_interval = None
    trainer._checkpoint_steps = (7,)

    def reached_checkpoint(**kwargs):
        raise RuntimeError("checkpoint selected")

    monkeypatch.setattr(trainer, "_get_checkpoint_path", reached_checkpoint)
    if due:
        with pytest.raises(RuntimeError, match="checkpoint selected"):
            trainer._maybe_save(snapshot)
    else:
        assert trainer._maybe_save(snapshot) is False
