"""Threaded im2col for the convolutions that run as unfold + one NPU GEMM, and for the weight gradient.

`nlc(x, kh, kw, dilation, padding, stride)` returns the (N*OH*OW, C*kh*kw) matrix (rows = output positions,
columns in F.unfold's (c, ky, kx) order) in one pass, with an autograd backward that is the threaded col2im.
PyTorch's own path is F.unfold -> transpose -> reshape: two passes over a matrix that is often tens of MB.
Returns None when it does not apply (not fp32 CPU, tracing, tiny inputs) and the caller keeps PyTorch's path.
RKNPU_IM2COL_KERNEL=0 turns it off; RKNPU_IM2COL_KERNEL_MIN is the smallest output (elements, default 1 << 16).
"""
import os

import torch

ENABLED = os.environ.get("RKNPU_IM2COL_KERNEL", "1") != "0"
MIN_ELEMS = int(os.environ.get("RKNPU_IM2COL_KERNEL_MIN", 1 << 16))


def _lib():
    from ._lib import default_npu
    return default_npu()


def available():
    from . import norm
    if not ENABLED or norm.in_native():
        return False
    from ._lib import npu_available
    return npu_available()


def _geom(x, kh, kw, dl, pd, st):
    N, C, H, W = x.shape
    OH = (H + 2 * pd[0] - dl[0] * (kh - 1) - 1) // st[0] + 1
    OW = (W + 2 * pd[1] - dl[1] * (kw - 1) - 1) // st[1] + 1
    return N, C, H, W, OH, OW


class _Im2col(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, kh, kw, dl, pd, st):
        N, C, H, W, OH, OW = _geom(x, kh, kw, dl, pd, st)
        xc = x.contiguous()
        out = torch.empty((N * OH * OW, C * kh * kw), dtype=torch.float32)
        _lib().im2col(False, xc.data_ptr(), out.data_ptr(), N, C, H, W, kh, kw, st[0], st[1], pd[0], pd[1], dl[0], dl[1],
                      OH, OW)
        ctx.geom = (N, C, H, W, kh, kw, st, pd, dl, OH, OW)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, g):
        N, C, H, W, kh, kw, st, pd, dl, OH, OW = ctx.geom
        gc = g.float().contiguous()
        dx = torch.empty((N, C, H, W), dtype=torch.float32)
        _lib().im2col(True, gc.data_ptr(), dx.data_ptr(), N, C, H, W, kh, kw, st[0], st[1], pd[0], pd[1], dl[0], dl[1],
                      OH, OW)
        return dx, None, None, None, None, None


def nlc(x, kh, kw, dilation=(1, 1), padding=(0, 0), stride=(1, 1)):
    if (x.dim() != 4 or x.dtype != torch.float32 or x.device.type != "cpu" or not available()
            or torch.jit.is_tracing() or torch.compiler.is_compiling()):
        return None
    from . import norm
    if norm._transformed(x):
        return None
    N, C, H, W, OH, OW = _geom(x, kh, kw, dilation, padding, stride)
    if OH < 1 or OW < 1 or N * OH * OW * C * kh * kw < MIN_ELEMS:
        return None
    return _Im2col.apply(x, int(kh), int(kw), tuple(dilation), tuple(padding), tuple(stride))
