"""Compatibility alias for :mod:xtuner.v1.module.residual.mudd."""

import sys

from xtuner.v1.module.residual import mudd as _implementation
from xtuner.v1.module.residual.mudd import Qwen35MUDD as Qwen35MUDD
from xtuner.v1.module.residual.mudd import Qwen35MUDDRoute as Qwen35MUDDRoute
from xtuner.v1.module.residual.mudd import Qwen35MUDDState as Qwen35MUDDState
from xtuner.v1.module.residual.mudd import _compiled_route as _compiled_route
from xtuner.v1.module.residual.mudd import _invoke_compiled_route as _invoke_compiled_route
from xtuner.v1.module.residual.mudd import _kernel_num_warps as _kernel_num_warps
from xtuner.v1.module.residual.mudd import _MUDDCombineTriton as _MUDDCombineTriton
from xtuner.v1.module.residual.mudd import _raise_dynamo_limits as _raise_dynamo_limits
from xtuner.v1.module.residual.mudd import _side_stream as _side_stream
from xtuner.v1.module.residual.mudd import _source_pointers as _source_pointers
from xtuner.v1.module.residual.mudd import _stack_endpoints as _stack_endpoints
from xtuner.v1.module.residual.mudd import _stack_scratch as _stack_scratch


# Keep both paths identical, including private helpers and monkeypatch targets.
sys.modules[__name__] = _implementation
