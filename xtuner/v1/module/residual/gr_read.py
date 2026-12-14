"""Four-stream GR read with a joint route projection and explicit BF16
activation storage."""

import torch
import triton
import triton.language as tl
from torch.nn import functional as F


@torch.compile(fullgraph=True, dynamic=False)
def _normalize(x, gain, eps):
    inv = torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + eps)
    return (x.float() * inv * (gain + 1)).to(x.dtype), inv


@torch.compile(fullgraph=True, dynamic=False)
def _activate(raw, width, streams):
    hidden = F.silu(raw[:, :width] / streams).contiguous()
    scales = (2 * torch.sigmoid(raw[:, width : width + streams] / streams)).contiguous()
    return hidden, scales


@torch.compile(fullgraph=True, dynamic=False)
def _mix(normalized, logits):
    return (logits.reshape_as(normalized).sigmoid() * normalized).sum(dim=-2) / normalized.shape[-2]


def _gate_grad(normalized, logits, grad_read):
    gates = torch.sigmoid(logits.reshape_as(normalized).float())
    return (grad_read.unsqueeze(-2).float() * normalized.float() * gates * (1 - gates) / normalized.shape[-2]).to(
        normalized.dtype
    )


_gate_grad_compiled = torch.compile(_gate_grad, fullgraph=True, dynamic=False)


@torch.compile(fullgraph=True, dynamic=False)
def _recompute_gate_grad(x, gain, inv, logits, grad_read):
    normalized = (x.float() * inv * (gain + 1)).to(x.dtype)
    return normalized, _gate_grad(normalized, logits, grad_read)


@torch.compile(fullgraph=True, dynamic=False)
def _projection_grad(raw, grad_hidden, grad_scales, width, streams):
    pre = raw[:, :width].float() / streams
    sig = pre.sigmoid()
    down = grad_hidden.float() * sig * (1 + pre * (1 - sig)) / streams
    if raw.shape[-1] == width:
        return down.to(raw.dtype)
    gates = (raw[:, width : width + streams].float() / streams).sigmoid()
    write = grad_scales.float() * (2 / streams) * gates * (1 - gates)
    return F.pad(torch.cat((down, write), dim=-1).to(raw.dtype), (0, raw.shape[-1] - width - streams))


@triton.jit
def _norm_backward(
    x_ptr,
    gain_ptr,
    inv_ptr,
    logits_ptr,
    proj_ptr,
    grad_read_ptr,
    skip_ptr,
    dx_ptr,
    partial_ptr,
    T: tl.constexpr,
    S: tl.constexpr,
    H: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_SKIP: tl.constexpr,
):
    # Each program reduces complete hidden rows for dx and contributes one
    # FP32 gain gradient per channel. The remaining token reduction is small.
    tile, stream = tl.program_id(0), tl.program_id(1)
    t = tile * BLOCK_T + tl.arange(0, BLOCK_T)
    h = tl.arange(0, BLOCK_H)
    mask = (t[:, None] < T) & (h[None, :] < H)
    idx = (t[:, None] * S + stream) * H + h[None, :]
    x = tl.load(x_ptr + idx, mask, other=0).to(tl.float32)
    gain = (tl.load(gain_ptr + stream * H + h, h < H, other=0).to(tl.float32) + 1).to(gain_ptr.dtype.element_ty)
    inv = tl.load(inv_ptr + t * S + stream, t < T, other=0).to(tl.float32)
    logits = tl.load(logits_ptr + idx, mask, other=0).to(tl.float32)
    proj = tl.load(proj_ptr + idx, mask, other=0).to(tl.float32)
    read = tl.load(grad_read_ptr + t[:, None] * H + h[None, :], mask, other=0).to(tl.float32)
    unit = x * inv[:, None]
    grad_norm = proj + read * tl.sigmoid(logits) / S
    grad_unit = grad_norm * gain[None, :]
    dx = (grad_unit - unit * (tl.sum(grad_unit * unit, axis=1) / H)[:, None]) * inv[:, None]
    if HAS_SKIP:
        dx = dx.to(x_ptr.dtype.element_ty) + tl.load(skip_ptr + idx, mask, other=0)
    tl.store(dx_ptr + idx, dx, mask)
    tl.store(partial_ptr + (tile * S + stream) * H + h, tl.sum(grad_norm * unit, axis=0), h < H)


class FusedGRRead(torch.autograd.Function):
    """Return the read, write scales and identity skip so their input gradients
    can be combined."""

    @staticmethod
    def forward(ctx, branches, gain, down, up, write, eps, save_normalized):
        ctx.set_materialize_grads(False)
        x = branches.reshape(-1, *gain.shape)
        streams = x.shape[1]
        normalized, inv = _normalize(x, gain, eps)
        # Pad only the four write rows to keep the combined GEMM tensor-core aligned.
        ctx.has_write = write is not None
        joint_weight = torch.cat((down, F.pad(write, (0, 0, 0, (-streams) % 16)))) if ctx.has_write else down
        raw = F.linear(normalized.flatten(1), joint_weight)
        hidden, scales = _activate(raw, down.shape[0], streams)
        logits = F.linear(hidden, up)
        values = _mix(normalized, logits)
        ctx.save_for_backward(
            branches, gain, joint_weight, up, raw, inv, hidden, logits, normalized if save_normalized else None
        )
        write_scales = scales.reshape(branches.shape[:-1]) if ctx.has_write else None
        return values.reshape(*branches.shape[:-2], -1), write_scales, branches

    @staticmethod
    def backward(ctx, grad_read, grad_scales, grad_skip):
        branches, gain, joint_weight, up, raw, inv, hidden, logits, normalized = ctx.saved_tensors
        streams, channels = gain.shape
        width = hidden.shape[-1]
        x = branches.reshape(-1, streams, channels)
        tokens = x.shape[0]
        if grad_read is None:
            grad_read = x.new_zeros((tokens, channels))
        if grad_scales is None:
            grad_scales = x.new_zeros((tokens, streams))
        grad_read = grad_read.reshape(tokens, channels).contiguous()
        if normalized is None:
            normalized, grad_logits = _recompute_gate_grad(x, gain, inv, logits, grad_read)
        else:
            grad_logits = _gate_grad_compiled(normalized, logits, grad_read)
        grad_logits = grad_logits.flatten(1)
        grad_up = grad_logits.T @ hidden
        grad_raw = _projection_grad(raw, grad_logits @ up, grad_scales.reshape(tokens, streams), width, streams)
        grad_joint = grad_raw.T @ normalized.flatten(1)
        grad_proj = grad_raw @ joint_weight
        tiles = triton.cdiv(tokens, 8)
        partial = torch.empty((tiles, streams, channels), dtype=torch.float32, device=x.device)
        dx = torch.empty_like(x)
        _norm_backward[(tiles, streams)](
            x,
            gain,
            inv,
            logits,
            grad_proj,
            grad_read,
            x if grad_skip is None else grad_skip.contiguous(),
            dx,
            partial,
            tokens,
            streams,
            channels,
            8,
            triton.next_power_of_2(channels),
            grad_skip is not None,
            num_warps=8,
        )
        return (
            dx.reshape_as(branches),
            partial.sum(dim=0).to(gain.dtype),
            grad_joint[:width],
            grad_up,
            grad_joint[width : width + streams] if ctx.has_write else None,
            None,
            None,
        )
