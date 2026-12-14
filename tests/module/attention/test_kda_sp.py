"""Real two-GPU coverage of grouped KDA sequence/head redistribution."""

import pytest
import torch
import torch.distributed as dist

from xtuner._testing import DeterministicDDPTestCase
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.module.attention.kda import KDAConfig, has_fla_kda
from xtuner.v1.utils.test_utils import init_data_mesh


@pytest.mark.skipif(not has_fla_kda or torch.cuda.device_count() < 2, reason="requires FLA and two CUDA GPUs")
class TestGroupedKDASequenceParallel(DeterministicDDPTestCase):
    @property
    def world_size(self):
        return 2

    def test_outputs_and_gradients_match_full_sequence(self):
        self._check_outputs_and_gradients(2, 4, 64)

    def test_production_outputs_and_gradients_match_full_sequence(self):
        self._check_outputs_and_gradients(12, 24, 1536)

    def _check_outputs_and_gradients(self, key_heads, value_heads, hidden_size):
        self.create_pg("cuda")
        torch.manual_seed(7)
        attention = (
            KDAConfig(num_key_heads=key_heads, num_value_heads=value_heads, head_dim=128, rms_norm_eps=1e-6)
            .build(hidden_size=hidden_size)
            .cuda()
            .bfloat16()
        )
        attention.A_log = torch.nn.Parameter(attention.A_log.float())
        attention.init_extra_weights()
        documents = tuple(torch.ones(1, n, device="cuda", dtype=torch.long) for n in (80, 48))
        full_context = SequenceContext.from_input_ids(documents, device="cuda")
        full_input = torch.randn(1, 128, hidden_size, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        upstream = torch.randn_like(full_input) * 0.01
        expected = attention(full_input, full_context)["projected_output"]
        expected.backward(upstream)
        expected_input_grad = full_input.grad.clone()
        expected_param_grads = {name: p.grad.clone() for name, p in attention.named_parameters()}
        attention.zero_grad(set_to_none=True)

        mesh = init_data_mesh("cuda", sp_size=2)["sp"]
        context = SequenceContext.from_input_ids(documents, device="cuda").split(mesh)
        start = context.sp_rank * 64
        local_input = full_input.detach()[:, start : start + 64].clone().requires_grad_()
        actual = attention(local_input, context)["projected_output"]
        actual.backward(upstream[:, start : start + 64])
        torch.testing.assert_close(actual, expected[:, start : start + 64], rtol=0.02, atol=0.02)
        torch.testing.assert_close(local_input.grad, expected_input_grad[:, start : start + 64], rtol=0.08, atol=0.02)
        for name, parameter in attention.named_parameters():
            assert parameter.grad is not None, name
            dist.all_reduce(parameter.grad, group=mesh.get_group())
            torch.testing.assert_close(parameter.grad, expected_param_grads[name], rtol=0.08, atol=0.02, msg=name)
