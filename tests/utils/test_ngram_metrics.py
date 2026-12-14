"""LongCat diagnostic parity, document boundaries, distributed reduction and resume."""

from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.utils.checkpoint import checkpoint

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.base import BaseModel
from xtuner.v1.module.longcat_ngram import LongCatNgramConfig, LongCatNgramEmbedding
from xtuner.v1.utils.internal_metrics import InternalMetricsConfig, flatten_internal_metrics_for_logs
from xtuner.v1.utils.ngram_usage import NgramUsage
from xtuner.v1.utils.training_metrics import TrainingMetricsRecorder


class Attention(nn.Module):
    def forward(self, value):
        return {"projected_output": value.sin() * 2}


class InputModel(nn.Module):
    embed_main_input = BaseModel.embed_main_input

    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(17, 24)
        self.longcat_ngram = LongCatNgramEmbedding(
            LongCatNgramConfig(vocab_size_ratio=0.5, embedding_dim=3), 17, 24, 2
        )
        self.longcat_ngram.initialize()
        layer = nn.Module()
        layer.self_attn = Attention()
        self.layers = nn.ModuleDict({"0": layer})
        self.config = SimpleNamespace()

    def forward(self, seq_ctx):
        contexts = seq_ctx if isinstance(seq_ctx, list) else [seq_ctx]
        fused = torch.cat([self.embed_main_input(ctx) for ctx in contexts], dim=1)
        return checkpoint(self.layers["0"].self_attn, fused, use_reentrant=False)["projected_output"]


def make_sequence():
    # The second packed document has no preceding EOS and still resets history.
    seq = SequenceContext.from_input_ids((torch.tensor([[1, 3, 2, 4]]), torch.tensor([[5, 6, 0, 7]])), device="cpu")
    return seq


def recorder_for(model):
    return TrainingMetricsRecorder(
        InternalMetricsConfig(collection_mode="training", groups=(), ngram_metrics_interval=10), model
    )


def test_metrics_preserve_output_gradients_rng_and_match_rms():
    torch.manual_seed(13)
    reference = InputModel()
    observed = deepcopy(reference)
    seq = make_sequence()
    recorder = recorder_for(observed)
    states = []
    try:
        for model, monitoring in ((reference, False), (observed, True)):
            torch.manual_seed(101)
            if monitoring:
                with recorder.step(10, 12):
                    output = model([seq, seq])
                    output.square().sum().backward()
                    # A later accumulation microbatch must not replace the first sample.
                    model(seq).sum().backward()
                    values = flatten_internal_metrics_for_logs(recorder.pop_metrics())
            else:
                output = model([seq, seq])
                output.square().sum().backward()
                model(seq).sum().backward()
            states.append((output.detach(), [p.grad.clone() for p in model.parameters()], torch.get_rng_state()))
        torch.testing.assert_close(states[0][0], states[1][0], rtol=0, atol=0)
        for left, right in zip(states[0][1], states[1][1], strict=True):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        assert torch.equal(states[0][2], states[1][2])
        base = reference.embed_tokens(seq.input_ids)
        ids = reference.longcat_ngram.hash(seq.raw_input_ids, seq.position_ids == 0)
        rows = reference.longcat_ngram.table(ids, base.dtype)
        for order in (2, 3, 4):
            start = (order - 2) * 4
            projected = sum(
                reference.longcat_ngram.projections[i](rows[..., i, :]).float() for i in range(start, start + 4)
            )
            expected = (projected.square().sum() / base.square().sum()).sqrt()
            assert values[f"engram/ngram_{order}_rms_ratio"] == pytest.approx(expected.item())
        fused = reference.embed_main_input(seq)
        expected = ((fused.sin() * 2).square().sum() / fused.square().sum()).sqrt()
        assert values["engram/first_attention_input_rms_ratio"] == pytest.approx(expected.item())
        assert values["engram/sampled_positions"] == 8
        history = recorder.ngram.usage.window[0][:, :4]
        np.testing.assert_array_equal(history[3], [4, 0, 0, 0])
        np.testing.assert_array_equal(history[4], [5, 0, 0, 0])
        np.testing.assert_array_equal(history[6], [0, 6, 5, 0])
        for step in (1, 11, 12):
            with recorder.step(step, 12):
                observed(seq)
                assert recorder.pop_metrics() == {}
        with recorder.step(20, 30):
            observed.eval()(seq)
            assert recorder.pop_metrics() == {}
    finally:
        recorder.close()
    assert not recorder.ngram.hooks


def test_padding_shard_history_and_checkpoint(tmp_path):
    model = InputModel()
    full = make_sequence()
    shard = SequenceContext(
        input_ids=full.input_ids[:, 2:7],
        raw_input_ids=full.input_ids,
        cu_seq_lens_q=full.cu_seq_lens_q,
        cu_seq_lens_k=full.cu_seq_lens_k,
        max_length_q=5,
        max_length_k=5,
        shard_start=2,
        position_ids=full.position_ids[:, 2:7],
        device="cpu",
    )
    recorder = recorder_for(model)
    try:
        with recorder.step(10, 30):
            model(shard)
            before = recorder.pop_metrics()["engram"]
        np.testing.assert_array_equal(recorder.ngram.usage.window[0][0, :4], [2, 3, 1, 0])
        assert before["sampled_positions"] == 5
        recorder.ngram.save_checkpoint(tmp_path)
        snapshot = recorder.ngram.usage.snapshot()
        with recorder.step(20, 30):
            model(full)
            expected = recorder.pop_metrics()["engram"]
        recorder.ngram.restore_checkpoint(tmp_path, 10)
        np.testing.assert_array_equal(recorder.ngram.usage.bits, snapshot["bits"])
        with recorder.step(20, 30):
            model(full)
            assert recorder.pop_metrics()["engram"] == expected
        missing = tmp_path / "legacy"
        recorder.ngram.restore_checkpoint(missing, 37)
        assert recorder.ngram.usage.start_step == 37
        with pytest.raises(RuntimeError, match="abort"):
            with recorder.step(30, 30):
                model(full)
                raise RuntimeError("abort")
        assert not recorder.ngram.in_forward and not recorder.ngram.squares
    finally:
        recorder.close()


def test_usage_matches_distinct_tuple_collision_definition():
    architecture = {"max_order": 2, "num_subtables": 2}
    usage = NgramUsage(architecture, (3, 5))
    samples = np.array([[1, 0, 0, 3], [1, 0, 0, 3], [2, 1, 0, 4], [3, 2, 1, 3]])
    values = usage.update(samples, 10)
    assert values["engram/ngram_2_collision_percent"] == pytest.approx(100 / 3)
    assert values["engram/ngram_2_joint_collision_percent"] == 0
    assert values["engram/ngram_2_sampled_coverage_percent"] == 50
    assert values["engram/ngram_2_window_row_visits_p50"] == 2
    assert values["engram/ngram_2_window_row_visits_p90"] == 3
    assert values["engram/ngram_2_window_row_visits_p99"] == 3
    assert values["engram/ngram_2_window_row_visits_max"] == 3
    assert values["engram/ngram_2_window_singleton_rows_percent"] == 50
    assert values["engram/ngram_2_window_top1pct_access_percent"] == 75
    for step in range(20, 130, 10):
        usage.update(samples, step)
    assert len(usage.window) == 10
    assert usage.covered.tolist() == [2, 2]
    assert usage.update(np.full((1, 4), -1), 130) == {}


def test_row_visit_statistics_pool_rows_and_select_hot_rows_per_table():
    usage = NgramUsage({"max_order": 2, "num_subtables": 2}, (211, 223))
    # Table 0 has 101 visited rows, so its top 1% rounds up to two rows.
    # Table 1 maps every lookup to one row, with a different concentration.
    unique = np.array([[token, 0, token, 211] for token in range(101)])
    sample = np.concatenate((unique, np.repeat(unique[:1], 99, axis=0)))
    values = usage.update(sample, 10)
    prefix = "engram/ngram_2_window_"
    assert values[prefix + "row_visits_p50"] == 1
    assert values[prefix + "row_visits_p90"] == 1
    assert values[prefix + "row_visits_p99"] == pytest.approx(99.01)
    assert values[prefix + "row_visits_max"] == 200
    assert values[prefix + "singleton_rows_percent"] == pytest.approx(100 * 100 / 102)
    assert values[prefix + "top1pct_access_percent"] == pytest.approx(75.25)


def test_row_visit_window_expiration_and_resume(tmp_path):
    architecture = {"max_order": 2, "num_subtables": 1}
    usage = NgramUsage(architecture, (101,))
    hot = np.tile([1, 0, 1], (100, 1))
    usage.update(hot, 10)
    later = np.array([[2, 0, 2]])
    for step in range(20, 110, 10):
        usage.update(later, step)
    path = tmp_path / "usage.npz"
    usage.save(path, usage.snapshot())
    restored = NgramUsage(architecture, (101,))
    restored.restore(path)
    # The old checkpoint format already contains everything needed for visit statistics.
    expected = usage.update(later, 110)
    assert restored.update(later, 110) == expected
    assert expected["engram/ngram_2_window_row_visits_p50"] == 10
    assert expected["engram/ngram_2_window_row_visits_max"] == 10
    assert expected["engram/ngram_2_window_singleton_rows_percent"] == 0
    assert expected["engram/ngram_2_window_top1pct_access_percent"] == 100
    assert expected["engram/collision_window_positions"] == 10
    assert usage.covered.tolist() == [2]


@pytest.mark.parametrize("valid_tokens", [0, 5, 300])
def test_sampling_bound_and_padding(valid_tokens):
    model = InputModel()
    tokens = (torch.arange(valid_tokens + 8) % 13 + 3).unsqueeze(0)
    seq = SequenceContext.from_input_ids((tokens,), device="cpu")
    seq.num_padding = 8
    recorder = recorder_for(model)
    try:
        with recorder.step(10, 10):
            model(seq)
            values = recorder.pop_metrics()
        if valid_tokens:
            assert values["engram"]["sampled_positions"] == min(valid_tokens, 256)
            sample = recorder.ngram.usage.window[0]
            positions = torch.arange(min(valid_tokens, 256)) * valid_tokens // min(valid_tokens, 256)
            np.testing.assert_array_equal(sample[:, 0], tokens[0, positions].numpy())
        else:
            assert values == {}
    finally:
        recorder.close()


def _distributed_worker(rank, directory):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method="file://" + directory + "/init")
    try:
        torch.set_num_threads(1)
        torch.manual_seed(19)
        model = InputModel()
        # Different magnitudes ensure global RMS differs from mean rank ratios.
        model.embed_tokens.weight.data.mul_(1 + rank * 3)
        seq = make_sequence()
        recorder = recorder_for(model)
        with recorder.step(10, 10):
            model(seq)
            local_squares = torch.stack(recorder.ngram.squares)
            dist.all_reduce(local_squares)
            result = recorder.pop_metrics()["engram"]
        expected = (local_squares[1] / local_squares[0]).sqrt().item()
        assert result["ngram_2_rms_ratio"] == pytest.approx(expected)
        if rank == 0:
            assert result["sampled_positions"] == 16
            assert recorder.ngram.usage.covered.sum() > 0
            # Identical row IDs on both ranks must double visit counts before reduction.
            window = recorder.ngram.usage.window[0]
            local_ids = window[:8, recorder.ngram.order : recorder.ngram.order + recorder.ngram.split]
            local_max = max(max(Counter(column).values()) for column in local_ids.T)
            assert result["ngram_2_window_row_visits_max"] == 2 * local_max
            assert result["ngram_2_window_singleton_rows_percent"] == 0
        else:
            assert recorder.ngram.usage is None
        recorder.close()
    finally:
        dist.destroy_process_group()


def test_global_squared_sums_and_rank_zero_usage(tmp_path):
    mp.spawn(_distributed_worker, args=(str(tmp_path),), nprocs=2, join=True)
