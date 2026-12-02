"""Threaded NEON kernels for small tensor ops that sat on the CPU critical path of a training step.

    sum_rows(g)      bias gradient of Linear     (g.sum(0) of a (M, N) fp32 matrix)
    sum_nchw(g)      bias gradient of Conv2d     (g.sum((0, 2, 3)) of an NCHW fp32 tensor)
    max_pool2d(...)  F.max_pool2d forward + backward (a byte per output instead of int64 indices)
    flip_weight(w)   the weight of a convolution's backward-data pass (channels swapped per group, taps flipped)

Profiled on a Rock 5B (three threads): aten::sum over dim 0 of a (1024, 2048) fp32 matrix took 5.4 ms (GPT-style
bias gradients added up to 47 ms of a 700 ms step), max_pool2d_with_indices on (8, 64, 64, 64) took 22 ms of a 430 ms
ResNet-18 step, and the reshape / transpose / flip / contiguous chain behind every conv backward-data weight 3.5 ms.
Every function returns None when it does not apply (other dtypes or devices, non-contiguous input, tiny tensors,
tracing, differentiable gradients) and the caller keeps PyTorch's path. RKNPU_TENSOROPS=0 turns them all off.
"""
import os

import torch

ENABLED = os.environ.get("RKNPU_TENSOROPS", "1") != "0"
MIN_SUM = int(os.environ.get("RKNPU_SUM_MIN", 1 << 20))        # elements (below ~1M the pool wake-up costs more)
MIN_POOL = int(os.environ.get("RKNPU_POOL_MIN", 1 << 16))      # input elements
MIN_FLIP = int(os.environ.get("RKNPU_WFLIP_MIN", 1 << 14))     # weight elements


def _lib():
    from ._lib import default_npu
    return default_npu()


def available():
    if not ENABLED:
        return False
    from . import norm
    if norm.in_native():
        return False
    from ._lib import npu_available
    return npu_available()


def _plain(t):
    """fp32 CPU tensor, contiguous, outside tracing / compilation."""
    return (t.dtype == torch.float32 and t.device.type == "cpu" and t.is_contiguous() and t.layout == torch.strided
            and not torch.jit.is_tracing() and not torch.compiler.is_compiling())


def sum_rows(g):
    """g.sum(0) for a 2-D fp32 matrix with at least 16 columns, or None."""
    if (g.dim() != 2 or g.shape[1] < 16 or g.numel() < MIN_SUM or not _plain(g) or not available()
            or (torch.is_grad_enabled() and g.requires_grad)):
        return None
    out = torch.empty(g.shape[1], dtype=torch.float32)
    _lib().sum_rows(g.data_ptr(), out.data_ptr(), g.shape[0], g.shape[1])
    return out


def sum_nchw(g):
    """g.sum((0, 2, 3)) for a 4-D contiguous fp32 tensor, or None."""
    if (g.dim() != 4 or g.numel() < MIN_SUM or not _plain(g) or not available()
            or (torch.is_grad_enabled() and g.requires_grad)):
        return None
    N, C, H, W = g.shape
    out = torch.empty(C, dtype=torch.float32)
    _lib().sum_nchw(g.data_ptr(), out.data_ptr(), N, C, H * W)
    return out


def flip_weight(w, groups):
    """w.reshape(G, Og, Cg, kh, kw).transpose(1, 2).reshape(G * Cg, Og, kh, kw).flip(2, 3).contiguous(), or None."""
    if (w.dim() != 4 or w.numel() < MIN_FLIP or not _plain(w) or not available()
            or (torch.is_grad_enabled() and w.requires_grad)):
        return None
    O, Cg, kh, kw = w.shape
    G = int(groups)
    if G < 1 or O % G:
        return None
    Og = O // G
    out = torch.empty((G * Cg, Og, kh, kw), dtype=torch.float32)
    _lib().wflip(w.data_ptr(), out.data_ptr(), G, Og, Cg, kh, kw)
    return out


# ---------------------------------------------------------------------------------------------------------
# max_pool2d
# ---------------------------------------------------------------------------------------------------------
def _pair(v, name):
    if isinstance(v, int):
        return v, v
    v = tuple(v)
    if len(v) == 1:
        return v[0], v[0]
    if len(v) != 2 or not all(isinstance(i, int) for i in v):
        raise TypeError(name)
    return v


def _out_size(n, k, s, p, d, ceil):
    num = n + 2 * p - d * (k - 1) - 1
    o = (-(-num // s) if ceil else num // s) + 1
    if ceil and (o - 1) * s >= n + p:           # the last window must start inside the input or its left padding
        o -= 1
    return o


class _MaxPool2d(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, geom):
        (kh, kw), (sy, sx), (pt, pl), (dly, dlx), (OH, OW) = geom
        N, C, H, W = x.shape
        y = torch.empty((N, C, OH, OW), dtype=torch.float32)
        code = torch.empty((N, C, OH, OW), dtype=torch.uint8)
        _lib().maxpool2d(False, x.data_ptr(), y.data_ptr(), code.data_ptr(), N * C, H, W, OH, OW, kh, kw, sy, sx, pt,
                         pl, dly, dlx)
        ctx.geom, ctx.in_shape = geom, (N, C, H, W)
        ctx.save_for_backward(code)
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, g):
        (code,) = ctx.saved_tensors
        (kh, kw), (sy, sx), (pt, pl), (dly, dlx), (OH, OW) = ctx.geom
        N, C, H, W = ctx.in_shape
        g = g.to(torch.float32).contiguous()
        dx = torch.empty((N, C, H, W), dtype=torch.float32)
        _lib().maxpool2d(True, g.data_ptr(), dx.data_ptr(), code.data_ptr(), N * C, H, W, OH, OW, kh, kw, sy, sx, pt,
                         pl, dly, dlx)
        return dx, None


def max_pool2d(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False):
    """F.max_pool2d on a contiguous NCHW fp32 CPU tensor, or None when the kernel does not apply."""
    x = input
    if return_indices or x.dim() != 4 or x.numel() < MIN_POOL or not _plain(x) or not available():
        return None
    try:
        k = _pair(kernel_size, "kernel_size")
        s = _pair(stride if stride not in (None, [], ()) else kernel_size, "stride")
        p = _pair(padding, "padding")
        d = _pair(dilation, "dilation")
    except TypeError:
        return None
    if k[0] * k[1] > 256 or min(k) < 1 or min(s) < 1 or min(d) < 1 or p[0] * 2 > k[0] or p[1] * 2 > k[1]:     # (PyTorch raises for these: let it)
        return None
    N, C, H, W = x.shape
    OH = _out_size(H, k[0], s[0], p[0], d[0], bool(ceil_mode))
    OW = _out_size(W, k[1], s[1], p[1], d[1], bool(ceil_mode))
    if OH < 1 or OW < 1:
        return None
    return _MaxPool2d.apply(x, (k, s, p, d, (OH, OW)))
