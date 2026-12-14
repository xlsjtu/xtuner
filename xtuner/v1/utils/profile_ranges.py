"""Eager Kineto annotations using the xtuner.L{level} naming convention."""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar

import torch


_level = ContextVar("xtuner_trace_level", default=0)
_off = nullcontext()


@contextmanager
def enable_ranges(level):
    token = _level.set(level)
    try:
        yield
    finally:
        _level.reset(token)


def profile_range(level, name):
    if torch.compiler.is_compiling():
        return nullcontext()
    if _level.get() < level:
        return _off
    return torch.profiler.record_function(f"xtuner.L{level}.{name}")


def compile_range(name):
    if torch.compiler.is_compiling() or _level.get() < 3:
        return _off
    return torch.profiler.record_function(f"compile:{name}")


def mark_compiled_backward(tensor, name):
    """Attribute the compiled autograd producer, even for multi-input MUDD
    layers."""
    if _level.get() < 2:
        return
    node = tensor.grad_fn
    if node is None or "CompiledFunctionBackward" not in node.name():
        return
    ranges = []

    def begin(grads):
        cm = torch.profiler.record_function(f"xtuner.L2.{name}.compiled_backward")
        cm.__enter__()
        ranges.append(cm)

    def end(grad_inputs, grad_outputs):
        ranges.pop().__exit__(None, None, None)

    node.register_prehook(begin)
    node.register_hook(end)
