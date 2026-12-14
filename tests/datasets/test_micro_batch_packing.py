"""CPU tests runnable directly without importing the training/kernel stack."""

import importlib.util
import sys
import types
import unittest
from pathlib import Path

import torch


# Load the actual data-protocol modules under an isolated package. This keeps
# the standalone CPU check independent of optional CUDA/transformers imports.
_ROOT = Path(__file__).resolve().parents[2] / "xtuner" / "v1" / "data_proto"
_PACKAGE = "_test_micro_batch_data_proto"
_package = types.ModuleType(_PACKAGE)
_package.__path__ = [str(_ROOT)]
sys.modules[_PACKAGE] = _package


def _load(name):
    spec = importlib.util.spec_from_file_location(f"{_PACKAGE}.{name}", _ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


SequenceContext = _load("sequence_context").SequenceContext
pack_micro_batches = _load("micro_batch").pack_micro_batches


def _item(ids, lengths, *, padding=0, labels=None, mask=False):
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    if labels is None:
        labels = [value + 100 for value in ids]
        if padding:
            labels[-padding:] = [-100] * padding
    result = {
        "seq_ctx": SequenceContext(
            input_ids=torch.tensor([ids], dtype=torch.long),
            cu_seq_lens_q=torch.tensor(cu, dtype=torch.int32),
            cu_seq_lens_k=torch.tensor(cu, dtype=torch.int32),
            max_length_q=max(lengths),
            max_length_k=max(lengths),
            num_padding=padding,
        ),
        "shifted_labels": torch.tensor([labels], dtype=torch.long),
    }
    if mask:
        result["loss_mask"] = result["shifted_labels"].ne(-100)
    return result


class TestMicroBatchPacking(unittest.TestCase):
    def test_one_is_exact_identity_even_for_custom_collators(self):
        for batch in ([], [{"custom": object()}], [_item([1, 2], [2])]):
            self.assertIs(pack_micro_batches(batch, 1), batch)

    def test_preserves_documents_positions_and_lookahead_labels(self):
        a = _item([1, 2, 3, 4, 5], [2, 3], labels=[2, 91, 4, 5, 92])
        b = _item([6, 7, 8], [3], labels=[7, 8, 93])
        a["seq_ctx"].seq_idx = torch.tensor([[0, 0, 1, 1, 1]], dtype=torch.int32)
        packed = pack_micro_batches([a, b], 2)
        self.assertEqual(len(packed), 1)
        ctx = packed[0]["seq_ctx"]
        self.assertEqual(ctx.input_ids.tolist(), [[1, 2, 3, 4, 5, 6, 7, 8]])
        self.assertEqual(packed[0]["shifted_labels"].tolist(), [[2, 91, 4, 5, 92, 7, 8, 93]])
        self.assertEqual(ctx.cu_seq_lens_q.tolist(), [0, 2, 5, 8])
        self.assertTrue(torch.equal(ctx.cu_seq_lens_q, ctx.cu_seq_lens_k))
        self.assertEqual(ctx.position_ids.tolist(), [[0, 1, 0, 1, 2, 0, 1, 2]])
        self.assertEqual(ctx.max_length_q.item(), 3)
        self.assertEqual(ctx.max_length_k.item(), 3)
        self.assertEqual(ctx.num_padding, 0)
        self.assertEqual(ctx.valid_sequence_length, 8)
        self.assertIsNone(ctx.seq_idx)
        self.assertIsNone(ctx.sequence_parallel_mesh)
        # Inputs, metadata, and caller-owned lists are not mutated.
        self.assertEqual(a["seq_ctx"].input_ids.tolist(), [[1, 2, 3, 4, 5]])
        self.assertEqual(a["seq_ctx"].cu_seq_lens_q.tolist(), [0, 2, 5])
        self.assertEqual(a["shifted_labels"].tolist(), [[2, 91, 4, 5, 92]])

    def test_groups_consecutive_rows_without_reordering(self):
        rows = [_item([i, i + 1], [2]) for i in (1, 3, 5, 7)]
        result = pack_micro_batches(rows, 2)
        self.assertEqual([row["seq_ctx"].input_ids.tolist() for row in result], [[[1, 2, 3, 4]], [[5, 6, 7, 8]]])
        self.assertEqual(pack_micro_batches(rows, 4)[0]["seq_ctx"].input_ids.tolist(), [list(range(1, 9))])

    def test_compacts_valid_prefixes_and_moves_all_padding_to_suffix(self):
        a = _item([1, 2, 3, 80, 81], [3, 1, 1], padding=2, mask=True)
        b = _item([4, 5, 82], [2, 1], padding=1, mask=True)
        result = pack_micro_batches([a, b], 2)[0]
        ctx = result["seq_ctx"]
        self.assertEqual(ctx.input_ids.tolist(), [[1, 2, 3, 4, 5, 80, 81, 82]])
        self.assertEqual(result["shifted_labels"].tolist(), [[101, 102, 103, 104, 105, -100, -100, -100]])
        self.assertEqual(result["loss_mask"].tolist(), [[True] * 5 + [False] * 3])
        self.assertEqual(ctx.cu_seq_lens_q.tolist(), [0, 3, 5, 8])
        self.assertEqual(ctx.position_ids.tolist(), [[0, 1, 2, 0, 1, 0, 1, 2]])
        self.assertEqual(ctx.num_padding, 3)
        self.assertEqual(ctx.valid_sequence_length, 5)
        self.assertEqual(ctx.mask.tolist(), [[True] * 5 + [False] * 3])
        self.assertEqual(a["seq_ctx"].input_ids.tolist(), [[1, 2, 3, 80, 81]])
        self.assertEqual(a["seq_ctx"].num_padding, 2)

    def test_preserves_explicit_valid_positions_and_masked_targets(self):
        a = _item([1, 2, 3], [3], labels=[2, -100, 4], mask=True)
        b = _item([4, 5], [2], mask=True)
        a["seq_ctx"].position_ids = torch.tensor([[9, 10, 11]])
        result = pack_micro_batches([a, b], 2)[0]
        self.assertEqual(result["seq_ctx"].position_ids.tolist(), [[9, 10, 11, 0, 1]])
        self.assertEqual(result["loss_mask"].tolist(), [[True, False, True, True, True]])

    def test_rejects_invalid_factors_and_incomplete_groups(self):
        for factor in (0, -1, True, False, 1.0, 2.0, "2", None):
            with self.subTest(factor=factor), self.assertRaisesRegex(ValueError, "positive integer"):
                pack_micro_batches([], factor)
        for batch in ([], [_item([1, 2], [2])]):
            with self.assertRaisesRegex(ValueError, "divisible"):
                pack_micro_batches(batch, 2)

    def test_rejects_unknown_or_inconsistent_item_fields(self):
        a, b = _item([1, 2], [2]), _item([3, 4], [2])
        a["custom_metadata"] = 1
        with self.assertRaisesRegex(ValueError, "custom_metadata"):
            pack_micro_batches([a, b], 2)
        a = _item([1, 2], [2], mask=True)
        with self.assertRaisesRegex(ValueError, "same collated fields"):
            pack_micro_batches([a, b], 2)
        with self.assertRaisesRegex(ValueError, "seq_ctx and shifted_labels"):
            pack_micro_batches([{"seq_ctx": a["seq_ctx"]}, b], 2)

    def test_rejects_sp_and_raw_shard_metadata(self):
        for field, value in (
            ("sequence_parallel_mesh", object()),
            ("_raw_input_ids", torch.tensor([[1, 2]])),
            ("_raw_inputs_embeds", torch.ones(1, 2, 3)),
            ("_shard_start", 1),
            ("_shard_size", 2),
        ):
            with self.subTest(field=field):
                a = _item([1, 2], [2])
                setattr(a["seq_ctx"], field, value)
                with self.assertRaisesRegex(ValueError, "before sequence-parallel"):
                    pack_micro_batches([a, _item([3, 4], [2])], 2)

    def test_rejects_multimodal_and_routed_contexts(self):
        for field in (
            "block_table", "inputs_embeds", "pixel_values", "image_grid_thw",
            "deepstack_visual_embeds", "visual_pos_masks", "num_img_tokens", "rollout_routed_experts",
        ):
            with self.subTest(field=field):
                a = _item([1, 2], [2])
                setattr(a["seq_ctx"], field, torch.ones(1))
                with self.assertRaisesRegex(ValueError, "text-only"):
                    pack_micro_batches([a, _item([3, 4], [2])], 2)

    def test_rejects_invalid_document_boundaries(self):
        for values in ([1, 2], [0, 1], [0, 2, 2], [0, 2, 1, 2]):
            with self.subTest(values=values):
                a = _item([1, 2], [2])
                a["seq_ctx"].cu_seq_lens_q = a["seq_ctx"].cu_seq_lens_k = torch.tensor(values, dtype=torch.int32)
                with self.assertRaisesRegex(ValueError, "strictly increase"):
                    pack_micro_batches([a, _item([3, 4], [2])], 2)
        a = _item([1, 2], [2])
        a["seq_ctx"].cu_seq_lens_k = torch.tensor([0, 1, 2], dtype=torch.int32)
        with self.assertRaisesRegex(ValueError, "equal query/key"):
            pack_micro_batches([a, _item([3, 4], [2])], 2)

    def test_rejects_padding_inside_a_document_or_with_valid_targets(self):
        a = _item([1, 2, 3, 0], [4], padding=1)
        with self.assertRaisesRegex(ValueError, "end at a document boundary"):
            pack_micro_batches([a, _item([4, 5], [2])], 2)
        a = _item([1, 2, 0], [2, 1], padding=1, labels=[2, 3, 7])
        with self.assertRaisesRegex(ValueError, "Padding labels"):
            pack_micro_batches([a, _item([4, 5], [2])], 2)
        a = _item([1, 2, 0], [2, 1], padding=1, mask=True)
        a["loss_mask"][0, -1] = True
        with self.assertRaisesRegex(ValueError, "zero on padding"):
            pack_micro_batches([a, _item([4, 5], [2], mask=True)], 2)

    def test_rejects_inconsistent_valid_length_and_shapes(self):
        a = _item([1, 2], [2])
        a["seq_ctx"].valid_sequence_length = 1
        with self.assertRaisesRegex(ValueError, "valid_sequence_length"):
            pack_micro_batches([a, _item([3, 4], [2])], 2)
        a = _item([1, 2], [2])
        a["shifted_labels"] = torch.tensor([[2]])
        with self.assertRaisesRegex(ValueError, "shifted_labels"):
            pack_micro_batches([a, _item([3, 4], [2])], 2)
        a = _item([1, 2], [2])
        a["seq_ctx"].position_ids = torch.zeros(3, 1, 2, dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "position_ids"):
            pack_micro_batches([a, _item([3, 4], [2])], 2)


if __name__ == "__main__":
    unittest.main()
