"""SP-replicated auxiliary metrics retain global microbatch contributions."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh

from xtuner.v1.loss.conceptlm_loss import ConceptLMLossConfig, ConceptLMLossContext, auxiliary_numerators
from xtuner.v1.model.utils.misc import ModelForwardExtraLogInfo


def _check(rank, directory):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=(Path(directory) / "rdzv").as_uri(), rank=rank, world_size=2)
    try:
        mesh = init_device_mesh("cpu", (2,))
        config = ConceptLMLossConfig(vq_weight=0.3, hlm_weight=0.7)
        contexts = []
        for ignored in ([0, 8], [0, 1, 8, 9]):
            labels = torch.arange(16).reshape(1, 16)
            labels[:, ignored] = -100
            seq = SimpleNamespace(
                input_ids=torch.zeros(1, 8, dtype=torch.long),
                cu_seq_lens_q=torch.tensor([0, 8, 16], dtype=torch.int32),
                valid_sequence_length=16,
                num_padding=0,
            )
            contexts.append(config.build({"seq_ctx": seq, "shifted_labels": labels}, mesh))
        ConceptLMLossContext.build_batches(contexts)
        torch.manual_seed(123)
        extra = ModelForwardExtraLogInfo()
        total, numerator, valid_targets = 0.0, 0.0, 0.0
        for context in contexts:
            concept = torch.randn(1, 4, 8)
            predicted = torch.randn_like(concept)
            codebooks = torch.randn(2, 4, 4)
            loss, statistics = context.forward(concept, predicted, codebooks)
            total += float(loss)
            extra.append(statistics)
            kwargs = context.loss_kwargs
            vq, hlm = auxiliary_numerators(concept, predicted, codebooks, kwargs.loss_mask, kwargs.boundaries.tolist())
            numerator += float(4 * (0.3 * vq + 0.7 * hlm))
            valid_targets += float(kwargs.loss_mask.sum())
        values = extra.get()
        assert values["concept_vq_loss"] + values["concept_hlm_loss"] == pytest.approx(total, abs=1e-6)
        assert total == pytest.approx(numerator / valid_targets, abs=1e-6)
        assert values["concept_valid_targets"] == valid_targets
        gathered = [None, None]
        dist.all_gather_object(gathered, values)
        assert gathered[0] == gathered[1]
    finally:
        dist.destroy_process_group()


def test_sp2_loss_decomposition_and_unique_target_counts(tmp_path):
    mp.spawn(_check, args=(str(tmp_path),), nprocs=2, join=True)
