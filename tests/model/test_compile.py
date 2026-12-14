from copy import deepcopy

import pytest
import torch
from torch import nn

from xtuner.v1.model import base as model_base
from xtuner.v1.model.base import BaseModel
from xtuner.v1.utils.compile import is_compiled_function


class CompileProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))

    def forward(self, value):
        return value * self.weight


@pytest.mark.parametrize("disable_dynamo", [False, True])
def test_compiled_module_deepcopy_uses_copied_parameters_and_gradients(monkeypatch, disable_dynamo):
    if disable_dynamo:
        monkeypatch.setenv("TORCHDYNAMO_DISABLE", "1")
    monkeypatch.setattr(model_base, "resolve_dotted_target", lambda _: CompileProbe.forward)
    model = nn.Module()
    model.probe = CompileProbe()
    BaseModel._compile_overwrite(model, "CompileProbe.forward", {"backend": "eager"})
    value = torch.tensor([3.0])
    torch.testing.assert_close(model.probe(value), torch.tensor([3.0]))
    copied = deepcopy(model)
    with torch.no_grad():
        copied.probe.weight.fill_(2.0)

    assert is_compiled_function(copied.probe.forward) is not disable_dynamo
    torch.testing.assert_close(copied.probe(value), torch.tensor([6.0]))
    copied.probe(value).sum().backward()
    torch.testing.assert_close(copied.probe.weight.grad, torch.tensor(3.0))
    assert model.probe.weight.grad is None
    torch.testing.assert_close(model.probe(value), torch.tensor([3.0]))
