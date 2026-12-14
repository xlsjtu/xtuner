"""Exercise NCP distributed logging and FSDP stage contracts."""

from datetime import timedelta
from pathlib import Path
from typing import Literal

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

from xtuner.v1.loss import CELossConfig, ce_loss
from xtuner.v1.model import base as model_base
from xtuner.v1.model.moe.ncp_stage import run_ncp_stage_microbatch
from xtuner.v1.module.lm_head import LMHead

from .test_ncp import context, small_model


_COMPONENT_KEYS = ("ncp_lm_loss", "ncp_vq_loss", "ncp_hlm_loss")


def _check_distributed_logs(rank: int, directory: str, mode: Literal["eager", "chunk"], z_loss: float) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(47)
    tmp_path = Path(directory)
    with pytest.MonkeyPatch.context() as patch:
        # Only device placement and GPU sublayers are substituted; all loss and
        # logging collectives below use real process groups.
        patch.setattr(model_base, "DEVICE", "cpu")
        patch.setattr(ce_loss, "DEVICE", "cpu")
        model = small_model(tmp_path, patch).eval()
        model.lm_head = LMHead(16, 32, bias=False)
        model.config.lm_loss_cfg = CELossConfig(mode=mode, chunk_size=3, logits_z_loss_alpha=z_loss)
        model.config.concept_vq_loss_weight = 0.3
        model.config.concept_hlm_loss_weight = 0.7
        batches = []
        for sample, valid_targets in enumerate((16, 12, 8, 0)):
            ids = (torch.arange(16).view(1, -1) * (sample + 1) + sample) % 32
            labels = (ids + 1) % 32
            labels[:, valid_targets:] = -100
            batches.append({"seq_ctx": context(ids, [8, 8]), "shifted_labels": labels})

        # Before initializing WORLD, compute the complete global batch serially.
        # This reference must differ from either rank's local partial sums.
        serial_contexts = model.build_loss_ctx_batch(batches)
        serial_outputs = [
            model._forward(batch["seq_ctx"], loss_ctx)
            for batch, loss_ctx in zip(batches, serial_contexts, strict=True)
        ]
        serial_components = torch.tensor(
            [[output.extra_info[key].item() for key in _COMPONENT_KEYS] for output in serial_outputs]
        )
        expected = serial_components.sum(0)
        assert torch.all(serial_components[:2].sum(0) > serial_components[2:].sum(0))

        dist.init_process_group(
            "gloo",
            init_method=(tmp_path / "rendezvous").as_uri(),
            rank=rank,
            world_size=2,
            timeout=timedelta(seconds=90),
        )
        try:
            local_batches = batches[rank * 2 : (rank + 1) * 2]
            loss_contexts = model.build_loss_ctx_batch(local_batches)
            outputs = [
                model._forward(batch["seq_ctx"], loss_ctx)
                for batch, loss_ctx in zip(local_batches, loss_contexts, strict=True)
            ]
            # Forward outputs already contain WORLD-summed contributions for each
            # microbatch, even on the rank with an entirely ignored microbatch.
            for index, output in enumerate(outputs):
                components = torch.stack([output.extra_info[key] for key in _COMPONENT_KEYS])
                torch.testing.assert_close(components, serial_components[index] + serial_components[index + 2])
                assert not components.requires_grad

            logs = model.post_micro_batch_forward(outputs)["logs_info"]
            actual = torch.tensor([logs[f"reduced_{key}"] for key in _COMPONENT_KEYS])
            torch.testing.assert_close(actual, expected)
            assert actual.sum().item() == pytest.approx(logs["reduced_llm_loss"])
            assert logs["reduced_llm_loss"] == pytest.approx(sum(output.loss.item() for output in serial_outputs))
            gathered = [torch.empty_like(actual) for _ in range(2)]
            dist.all_gather(gathered, actual)
            torch.testing.assert_close(gathered[0], gathered[1], rtol=0, atol=0)
        finally:
            dist.destroy_process_group()


class TestNCPDistributedLogs:
    @pytest.mark.parametrize("mode", ["eager", "chunk"])
    @pytest.mark.parametrize("z_loss", [0.0, 0.03])
    def test_global_components_match_serial_batch_and_total(
        self, tmp_path: Path, mode: Literal["eager", "chunk"], z_loss: float
    ) -> None:
        torch.multiprocessing.spawn(_check_distributed_logs, args=(str(tmp_path), mode, z_loss), nprocs=2, join=True)


def _check_fsdp_variable_concepts(rank: int, directory: str) -> None:
    from torch.distributed.tensor import DTensor

    use_cuda = torch.cuda.device_count() >= 2
    device = torch.device("cuda", rank) if use_cuda else torch.device("cpu")
    if use_cuda:
        torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.manual_seed(49)
    dist.init_process_group(
        "nccl" if use_cuda else "gloo",
        init_method=(Path(directory) / "variable-concepts-rendezvous").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=120),
    )
    try:
        with pytest.MonkeyPatch.context() as patch:
            model = small_model(Path(directory), patch).to(device)
        model.config.return_hidden_states = False
        mesh = init_device_mesh(device.type, (2,))
        fully_shard(model.layers["1"], mesh=mesh)

        lengths = [[3, 1], [3, 1]] if rank == 0 else [[3, 1], [3, 2]]
        contexts = [
            context(torch.zeros(1, sum(document), dtype=torch.long, device=device), document) for document in lengths
        ]
        hidden = [torch.randn(1, sum(document), 16, device=device) for document in lengths]
        outputs = [{"router_logits": None, "router_weights": None} for _ in hidden]
        hidden_outputs = run_ncp_stage_microbatch(
            model, hidden, contexts, 1, 2, model.stage_reads["predictor"], False, outputs
        )
        assert all(torch.isfinite(value).all() for value in hidden_outputs)
        sum(value.sum() for value in hidden_outputs).backward()
        for name, parameter in model.layers["1"].named_parameters():
            if not parameter.requires_grad:
                continue
            assert parameter.grad is not None, name
            local_grad = parameter.grad.to_local() if isinstance(parameter.grad, DTensor) else parameter.grad
            assert torch.isfinite(local_grad).all(), name

        list_calls = [None, None]
        dist.all_gather_object(list_calls, model.layers["1"].list_calls)
        assert list_calls == [0, 0]
    finally:
        dist.destroy_process_group()


def test_fsdp_variable_concepts_use_same_layer_call_path(tmp_path):
    torch.multiprocessing.spawn(_check_fsdp_variable_concepts, args=(str(tmp_path),), nprocs=2, join=True)
