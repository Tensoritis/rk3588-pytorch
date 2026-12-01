"""CPU flash attention (NEON, fp32) for F.scaled_dot_product_attention calls that are not routed to the NPU
(head size below 128 or small problems). PyTorch's aarch64 build runs its generic flash-attention kernel, which
is a quarter to a third of a small-head transformer training step; this kernel is tiled with an online softmax,
recomputes the probabilities in the backward pass (no L x S matrix is stored) and uses the library's thread pool.

`sdpa(...)` returns None when it does not apply (other devices, dropout, head size not a multiple of 4 or above
256, a mask that needs a gradient, small problems, tracing / functorch) and the caller uses PyTorch's own call.
bf16 / fp16 inputs are computed in fp32 (the A76 has no bf16 arithmetic) and the result is cast back.
RKNPU_ATTN_CPU=0 turns it off; RKNPU_ATTN_CPU_MIN is the smallest B*L*S*E (default 1 << 20).
"""
import math
import os

import torch

ENABLED = os.environ.get("RKNPU_ATTN_CPU", "1") != "0"
MIN_WORK = int(os.environ.get("RKNPU_ATTN_CPU_MIN", 1 << 20))
_MAXD = 256


def _lib():
    from ._lib import default_npu
    return default_npu()


def available():
    from . import norm
    if not ENABLED or norm.in_native():
        return False
    from ._lib import npu_available
    return npu_available()


def _c32(t):
    return t.detach().float().contiguous() if t.dtype != torch.float32 or not t.is_contiguous() else t.detach()


class _Attn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask, moff, mrs, scale, causal):
        B, L, E = q.shape
        S, Ev = v.shape[1], v.shape[2]
        qc, kc, vc = _c32(q), _c32(k), _c32(v)
        out = torch.empty((B, L, Ev), dtype=torch.float32)
        lse = torch.empty((B, L), dtype=torch.float32)
        _lib().attention(False, qc.data_ptr(), kc.data_ptr(), vc.data_ptr(), mask.data_ptr() if mask is not None else 0,
                         moff.data_ptr() if moff is not None else 0, mrs, causal, scale, out.data_ptr(), lse.data_ptr(),
                         0, 0, 0, 0, B, L, S, E, Ev)
        ctx.save_for_backward(out)
        ctx.q, ctx.k, ctx.v, ctx.lse = qc, kc, vc, lse
        ctx.mask, ctx.moff, ctx.mrs, ctx.scale, ctx.causal = mask, moff, mrs, scale, causal
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, g):
        (out,) = ctx.saved_tensors
        q, k, v, lse = ctx.q, ctx.k, ctx.v, ctx.lse
        B, L, E = q.shape
        S, Ev = v.shape[1], v.shape[2]
        gc = g.float().contiguous()
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        mask, moff = ctx.mask, ctx.moff
        _lib().attention(True, q.data_ptr(), k.data_ptr(), v.data_ptr(), mask.data_ptr() if mask is not None else 0,
                         moff.data_ptr() if moff is not None else 0, ctx.mrs, ctx.causal, ctx.scale, out.data_ptr(),
                         lse.data_ptr(), gc.data_ptr(), dq.data_ptr(), dk.data_ptr(), dv.data_ptr(), B, L, S, E, Ev)
        return dq, dk, dv, None, None, None, None, None


def _mask_args(attn_mask, lead, L, S):
    """-> (additive fp32 mask tensor, per-batch element offsets, row stride) or None if it cannot be expressed."""
    m = attn_mask
    if m.dtype == torch.bool:
        m = torch.zeros(m.shape, dtype=torch.float32).masked_fill_(~m, float("-inf"))
    elif m.is_floating_point():
        m = m.detach().float()
    else:
        return None
    try:
        m = m.expand(*lead, L, S)
    except RuntimeError:
        return None
    if m.stride(-1) != 1:                                  # broadcast along the key dim: materialize
        m = m.contiguous()
    st = m.stride()
    off = torch.zeros(1, dtype=torch.int64)
    for d, n in enumerate(lead):
        off = (off.view(-1, 1) + torch.arange(n, dtype=torch.int64).view(1, -1) * st[d]).reshape(-1)
    return m, off.contiguous(), st[-2]


def sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    if (not available() or dropout_p or q.dim() < 3 or q.device.type != "cpu" or k.device.type != "cpu"
            or v.device.type != "cpu" or torch.jit.is_tracing() or torch.compiler.is_compiling()):
        return None
    if q.dtype not in (torch.float32, torch.bfloat16, torch.float16) or k.dtype != q.dtype or v.dtype != q.dtype:
        return None
    if attn_mask is not None:
        if is_causal or not isinstance(attn_mask, torch.Tensor) or (attn_mask.requires_grad and torch.is_grad_enabled()):
            return None
    if enable_gqa:
        if q.dim() < 4 or k.dim() < 4:
            return None
        hq, hk = q.shape[-3], k.shape[-3]
        if hk == 0 or hq % hk or v.shape[-3] != hk:
            return None
        if hq != hk:
            k = k.repeat_interleave(hq // hk, dim=-3)
            v = v.repeat_interleave(hq // hk, dim=-3)
    if q.shape[:-2] != k.shape[:-2] or k.shape[:-2] != v.shape[:-2] or q.shape[-1] != k.shape[-1] \
            or k.shape[-2] != v.shape[-2]:
        return None
    lead = tuple(q.shape[:-2])
    L, E = q.shape[-2:]
    S, Ev = v.shape[-2:]
    if E % 4 or Ev % 4 or E > _MAXD or Ev > _MAXD or E == 0 or Ev == 0 or L == 0 or S == 0:
        return None
    B = 1
    for n in lead:
        B *= n
    if B * L * S * E < MIN_WORK:
        return None
    from . import norm
    if norm._transformed(q):
        return None
    mask = moff = None
    mrs = 0
    if attn_mask is not None:
        r = _mask_args(attn_mask, lead, L, S)
        if r is None:
            return None
        mask, moff, mrs = r
    sc = float(scale) if scale is not None else 1.0 / math.sqrt(E)
    out = _Attn.apply(q.reshape(B, L, E), k.reshape(B, S, E), v.reshape(B, S, Ev), mask, moff, mrs, sc,
                      bool(is_causal))
    return out.reshape(*lead, L, Ev).to(q.dtype)
