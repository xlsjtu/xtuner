"""Native packed padding must be excluded from the real QB statistics path."""

import pytest
import torch
from test_obfd import Chunks, chunks

from xtuner.v1.datasets.interntrain.h_native import convert_batch
from xtuner.v1.datasets.interntrain.prefetch import collate_sample
from xtuner.v1.datasets.interntrain.vendor.weighted_dataset import StreamingWeightedDataset
from xtuner.v1.module.router.quantile_balancing import QuantileBalanceTracker, quantile_routing


def packed_batch(packing, length):
    from internlm.data.streaming.packed_dataset import StreamingPackedDatasetWithPad

    from xtuner.v1.datasets.interntrain.obfd_packer import StreamingPackedDatasetWithOBFD

    kwargs = dict(
        name="sample",
        dataset=Chunks([chunks([length])]),
        packed_length=5,
        padding_idx=0,
        dataset_type_id=0,
        drop_last=False,
    )
    if packing == "obfd":
        packer = StreamingPackedDatasetWithOBFD(**kwargs, buffer_tokens=5, buffer_documents=4)
    else:
        packer = StreamingPackedDatasetWithPad(**kwargs)
    weighted = StreamingWeightedDataset([packer], dataset_weights=[1.0], seed=42, dp_rank=0, cursor_deltas=True)
    batch = collate_sample(next(iter(weighted)))
    return batch["inputs"], batch["labels"]


@pytest.mark.parametrize("packing", ["native_pad", "obfd"])
@pytest.mark.parametrize("length", [3, 5])
def test_native_packing_context_masks_real_qb_histogram_and_bias(packing, length):
    inputs, labels = packed_batch(packing, length)
    result = convert_batch((inputs, labels))[0]
    ctx = result["seq_ctx"]
    assert ctx.num_padding == result["padding_tokens"] == 5 - length
    assert ctx.mask.tolist() == [[i < length for i in range(5)]]
    logits = torch.randn(5, 8, generator=torch.Generator().manual_seed(42))
    bias, expected_bias = torch.zeros(8), torch.zeros(8)
    actual, reference = (QuantileBalanceTracker(8, 1000, "cpu") for _ in range(2))
    actual.begin_step(bias)
    reference.begin_step(expected_bias)
    quantile_routing(logits, bias, 2, 1.0, actual, True, ctx.mask)
    quantile_routing(logits[:length], expected_bias, 2, 1.0, reference, True, torch.ones(length).bool())
    assert actual.histogram.sum(1).tolist() == [length] * 8
    torch.testing.assert_close(actual.histogram, reference.histogram, rtol=0, atol=0)
    actual.finish_step(bias, 2, None)
    reference.finish_step(expected_bias, 2, None)
    torch.testing.assert_close(bias, expected_bias, rtol=0, atol=0)


def test_internal_padding_is_rejected_before_context_creation():
    inputs, labels = packed_batch("native_pad", 3)
    inputs["padding_mask"][0] = torch.tensor([False, True, False, False, True])
    with pytest.raises(ValueError, match="contiguous suffix"):
        convert_batch((inputs, labels))


def test_supervised_padding_is_rejected():
    inputs, labels = packed_batch("obfd", 3)
    labels[0, -1] = 4
    with pytest.raises(ValueError, match="labels must be ignored"):
        convert_batch((inputs, labels))
