"""CPU tests with the pinned official class and independent scalar hash
oracle."""

import copy
from types import SimpleNamespace

import pytest
import torch
from official_reference import NgramEmbedding

from xtuner.v1.module.longcat_ngram import LongCatNgramConfig, LongCatNgramEmbedding
from xtuner.v1.module.longcat_ngram.inference import NgramInferenceSession
from xtuner.v1.module.longcat_ngram.optim import configure_ngram_optimizer


def make_module(amplification="none", order=4, splits=4, hidden=25):
    config = LongCatNgramConfig(
        max_order=order, num_subtables=splits, vocab_size_ratio=1.5, amplification=amplification
    )
    module = LongCatNgramEmbedding(config, 17, hidden, 2)
    module.initialize()
    return module


class TestLongCatNgram:
    @pytest.mark.parametrize("order,splits", [(2, 1), (4, 4), (7, 2)])
    def test_hash_matches_big_integer_oracle(self, order, splits):
        module = make_module(order=order, splits=splits)
        tokens = torch.tensor([[5, 1, 2, 7, 9, 2, 2, 4], [1, 5, 7, 2, 8, 9, 6, 0]])
        starts = torch.zeros_like(tokens, dtype=torch.bool)
        starts[1, 6] = True
        expected = torch.empty((*tokens.shape, len(module.rows)), dtype=torch.long)
        for batch in range(tokens.shape[0]):
            begin = 0
            for t in range(tokens.shape[1]):
                if starts[batch, t] or (t and tokens[batch, t - 1] == 2):
                    begin = t
                offset = 0
                for slot, rows in enumerate(module.rows):
                    value = sum(
                        int(tokens[batch, t - lag]) * 17**lag for lag in range(min(slot // splits + 2, t - begin + 1))
                    )
                    expected[batch, t, slot] = value % rows + offset
                    offset += rows
        torch.testing.assert_close(module.hash(tokens, starts), expected, rtol=0, atol=0)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_official_forward_and_fp32_gradients(self, dtype):
        module = make_module().to(dtype=dtype)
        config = SimpleNamespace(
            vocab_size=17,
            hidden_size=25,
            emb_neighbor_num=4,
            emb_split_num=4,
            ngram_vocab_size_ratio=1.5,
            eos_token_id=2,
            pad_token_id=None,
        )
        base = torch.nn.Embedding(17, 25).to(dtype=dtype)
        reference = NgramEmbedding(config, copy.deepcopy(base)).to(dtype=dtype)
        offset = 0
        with torch.no_grad():
            for index, rows in enumerate(module.rows):
                reference.embedders[index].weight.copy_(module.table.weight[offset : offset + rows])
                reference.post_projs[index].weight.copy_(module.projections[index].weight)
                offset += rows
        tokens = torch.tensor([[5, 7, 2, 6, 0, 2, 2, 4], [1, 1, 1, 1, 5, 7, 3, 2]])
        output = module(base(tokens), module.hash(tokens))
        expected = reference(tokens)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        if dtype == torch.float32:
            gradient = torch.randn_like(output)
            output.backward(gradient)
            expected.backward(gradient)
            torch.testing.assert_close(base.weight.grad, reference.word_embeddings.weight.grad, rtol=0, atol=0)
            torch.testing.assert_close(
                module.table.weight.grad,
                torch.cat([item.weight.grad for item in reference.embedders]),
                rtol=1e-6,
                atol=1e-7,
            )
            for actual, oracle in zip(module.projections, reference.post_projs):
                torch.testing.assert_close(actual.weight.grad, oracle.weight.grad, rtol=0, atol=0)

    @pytest.mark.parametrize("embedding_dim", (None, 3))
    def test_default_scaling_and_optimizer_groups(self, embedding_dim):
        config = LongCatNgramConfig(table_parameter_budget=1000, embedding_dim=embedding_dim)
        assert config.amplification == "sqrt_hidden"
        module = LongCatNgramEmbedding(config, 17, 25, 2)
        module.initialize()
        base = torch.randn(1, 3, 25)
        ids = module.hash(torch.tensor([[1, 3, 2]]))
        reference = base
        rows = module.table(ids, base.dtype)
        for index, projection in enumerate(module.projections):
            reference = reference + projection(rows[..., index, :])
        torch.testing.assert_close(module(base, ids), reference / 13 * 5, rtol=0, atol=0)
        optimizer = torch.optim.AdamW(module.parameters(), lr=1e-3, weight_decay=0.1)
        configure_ngram_optimizer(module, optimizer)
        assert len(optimizer.param_groups) == 2
        table_group = next(group for group in optimizer.param_groups if group.get("longcat_table"))
        assert table_group["lr"] == 5e-3
        assert table_group["weight_decay"] == 0
        assert table_group["params"] == [module.table.weight]
        assert sum(len(group["params"]) for group in optimizer.param_groups) == len(list(module.parameters()))

    def test_master_precision_and_meta_materialization(self):
        module = make_module()
        weight = module.table.weight.detach().clone()
        module.bfloat16()
        torch.testing.assert_close(module.table.weight, weight, rtol=0, atol=0)
        assert module.projections[0].weight.dtype == torch.bfloat16
        with torch.device("meta"):
            empty = make_module()
        empty.to_empty(device="cpu")
        empty.initialize()
        torch.testing.assert_close(empty.table.weight, weight, rtol=0, atol=0)
        torch.testing.assert_close(empty.architecture_fingerprint, empty._fingerprint())

    def test_checkpoint_rejects_same_shape_different_semantics(self):
        module = make_module()
        changed = make_module(amplification="sqrt_hidden")
        with pytest.raises(ValueError, match="architecture"):
            changed.load_state_dict(module.state_dict())
        module.load_state_dict(copy.deepcopy(module.state_dict()))

    def test_capacity_validation_and_floor_width(self):
        default = LongCatNgramConfig()
        assert default.vocab_size_ratio == 78 and default.table_parameter_budget is None
        assert LongCatNgramConfig.model_validate_json(default.model_dump_json()) == default
        with pytest.raises(ValueError, match="exactly one"):
            LongCatNgramConfig(vocab_size_ratio=None, table_parameter_budget=None)
        with pytest.raises(ValueError, match="exactly one"):
            LongCatNgramConfig(table_parameter_budget=1000, vocab_size_ratio=1)
        config = LongCatNgramConfig(table_parameter_budget=1000)
        assert config.vocab_size_ratio is None
        assert LongCatNgramConfig.model_validate_json(config.model_dump_json()) == config
        with pytest.raises(ValueError, match="exactly one"):
            LongCatNgramConfig(table_parameter_budget=1000, vocab_size_ratio=78)
        rows, width = config.table_shape(17, 25)
        assert width == 2
        assert 0 <= 1000 - sum(rows) * width < width * config.table_count

    def test_cpu_prefetch_history_reorder_and_retirement(self):
        module = make_module().eval()
        reference = copy.deepcopy(module)
        session = NgramInferenceSession(module, "cpu", dtype=torch.float32)
        try:
            with torch.inference_mode():
                prompt = torch.tensor([[1, 5, 2], [4, 3, 6]])
                handle = session.prefetch(prompt, ("a", "b"))
                with pytest.raises(RuntimeError, match="previous prefetch"):
                    session.prefetch(prompt, ("a", "b"))
                torch.testing.assert_close(handle.wait(), reference.table(reference.hash(prompt), torch.float32))
                suffix = torch.tensor([[7, 8], [9, 1]])
                expected_tokens = torch.cat((prompt.flip(0), suffix), dim=1)
                expected = reference.table(reference.hash(expected_tokens)[:, -2:], torch.float32)
                torch.testing.assert_close(session.prefetch(suffix, ("b", "a")).wait(), expected, rtol=0, atol=0)
                session.retire(("a",))
                fresh = session.prefetch(suffix[:1], ("a",)).wait()
                torch.testing.assert_close(fresh, reference.table(reference.hash(suffix[:1]), torch.float32))
        finally:
            session.close()

    def test_cosine_warmup_keeps_table_lr_ratio_through_minimum(self):
        from torch.optim.lr_scheduler import LinearLR, SequentialLR

        from xtuner.v1.module.longcat_ngram.optim import scaled_cosine_scheduler

        module = make_module()
        optimizer = torch.optim.AdamW(module.parameters(), lr=1e-3)
        configure_ngram_optimizer(module, optimizer)
        warmup = LinearLR(optimizer, start_factor=0.1, total_iters=3)
        decay = scaled_cosine_scheduler(optimizer, 7, 1e-5)
        scheduler = SequentialLR(optimizer, [warmup, decay], milestones=[3])
        for step in range(11):
            ordinary, table = optimizer.param_groups
            assert table["lr"] == pytest.approx(ordinary["lr"] * 5)
            if step == 10:
                assert ordinary["lr"] == pytest.approx(1e-5)
            optimizer.step()
            scheduler.step()

    def test_prefetch_failure_close_and_capacity(self):
        module = make_module().eval()
        session = NgramInferenceSession(module, "cpu", dtype=torch.float32, workers=1)
        try:
            with torch.inference_mode():
                first = session.prefetch(torch.tensor([[1, 3]]), ("a",))
                first.future.result()
                # Completed but unconsumed rows still hold one capacity slot.
                assert not session.capacity.acquire(blocking=False)
                with pytest.raises(RuntimeError, match="queue is full"):
                    session.prefetch(torch.tensor([[5]]), ("b",))
                first.wait()
                assert session.capacity.acquire(blocking=False)
                session.capacity.release()
                last = session.prefetch(torch.tensor([[4]]), ("a",))
                session.close()
                last.wait()
                assert not session.histories
                with pytest.raises(RuntimeError, match="closed"):
                    session.prefetch(torch.tensor([[4]]), ("b",))
        finally:
            session.close()
