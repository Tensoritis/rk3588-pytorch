"""NEON kernels for LayerNorm, GroupNorm / InstanceNorm, softmax, log-softmax, cross-entropy and the attention
softmax, forward and backward, fp32 or bf16, on the library's CPU thread pool.

Once the matmuls are on the NPU these are what is left of a transformer or diffusion training step, and PyTorch's
aarch64 builds run most of them through generic kernels (bf16 ones especially). Under npu_mode() F.layer_norm,
F.group_norm, F.instance_norm, F.softmax, F.log_softmax and F.cross_entropy (and so nn.LayerNorm, nn.GroupNorm,
nn.CrossEntropyLoss ...) use them automatically; convert() swaps the corresponding modules. Every function returns
None when it doesn't apply (other devices / dtypes, small tensors, unsupported arguments) and the caller falls back
to PyTorch. Double backward (create_graph=True) works: it is computed with PyTorch's own differentiable ops.
RKNPU_NORM=0 turns the kernels off.
"""
import contextlib
import math
import os
import threading

import torch
import torch.nn.functional as F

ENABLED = os.environ.get("RKNPU_NORM", "1") != "0"
# Below these sizes (elements) PyTorch's own call is as fast or faster (Python overhead and the thread pool's wake-up
# dominate). Measured on a Rock 5B with 3 threads: bench/bench_kernels.py. MIN_ELEMS (RKNPU_NORM_MIN) overrides all.
_MIN = {"layer": 65536, "group": 262144, "softmax": 1 << 20, "log_softmax": 262144, "cross_entropy": 262144,
        "attention": 32768}
MIN_ELEMS = int(os.environ["RKNPU_NORM_MIN"]) if "RKNPU_NORM_MIN" in os.environ else None
SOFTMAX, LOG_SOFTMAX, SOFTMAX_BWD, LOG_SOFTMAX_BWD, CE_FWD, CE_BWD = range(6)
_DTYPES = (torch.float32, torch.bfloat16)

_local = threading.local()


@contextlib.contextmanager
def native():
    """PyTorch's own implementations inside this block, even under npu_mode()."""
    prev = getattr(_local, "native", False)
    _local.native = True
    try:
        yield
    finally:
        _local.native = prev


def in_native():
    return getattr(_local, "native", False)


def _lib():
    from ._lib import default_npu
    return default_npu()


def available():
    if not ENABLED or in_native():
        return False
    from ._lib import npu_available
    return npu_available()


def _ok(x, kind):
    return (x.device.type == "cpu" and x.dtype in _DTYPES and x.layout == torch.strided
            and x.numel() >= (MIN_ELEMS if MIN_ELEMS is not None else _MIN[kind]) and not torch.jit.is_tracing() and not torch.compiler.is_compiling()
            and not _transformed(x))


def _transformed(x):
    """Inside torch.func transforms (vmap, grad ...) there are no data pointers to hand to a C kernel."""
    f = getattr(torch._C, "_are_functorch_transforms_active", None)
    return bool(f()) if f is not None else False


def _ptr(t):
    return t.data_ptr() if t is not None else 0


def _f32(t):
    """A contiguous fp32 copy (or view) of a parameter vector."""
    return None if t is None else t.detach().to(torch.float32).contiguous()


def _double_backward(fn, inputs, grad_out, needs):
    """backward() under create_graph=True: differentiate PyTorch's own op, which supports higher orders."""
    with native():
        out = fn()
        wanted = [t for t, n in zip(inputs, needs) if n and t is not None]
        grads = iter(torch.autograd.grad(out, wanted, grad_out, create_graph=True, allow_unused=True))
    return [next(grads) if (n and t is not None) else None for t, n in zip(inputs, needs)]


# ---------------------------------------------------------------------------------------
# LayerNorm / GroupNorm
# ---------------------------------------------------------------------------------------
class _Norm(torch.autograd.Function):
    """spec = (units, nseg, seg, per_element_params, groups); ref = PyTorch's op, for double backward."""

    @staticmethod
    def forward(ctx, x, w, b, eps, spec, ref):
        units, nseg, seg, elem, groups = spec
        xc = x.contiguous()
        wf, bf = _f32(w), _f32(b)
        y = torch.empty_like(xc)
        mean = torch.empty(units, dtype=torch.float32)
        rstd = torch.empty(units, dtype=torch.float32)
        _lib().norm(False, xc.dtype == torch.bfloat16, xc.data_ptr(), 0, _ptr(wf), _ptr(bf), y.data_ptr(),
                    mean.data_ptr(), rstd.data_ptr(), 0, 0, units, nseg, seg, elem, groups, eps)
        ctx.save_for_backward(x, w, b, mean, rstd)
        ctx.spec, ctx.eps, ctx.ref = spec, eps, ref
        return y

    @staticmethod
    def backward(ctx, gy):
        x, w, b, mean, rstd = ctx.saved_tensors
        needs = ctx.needs_input_grad[:3]
        if torch.is_grad_enabled():
            return (*_double_backward(lambda: ctx.ref(x, w, b, ctx.eps), (x, w, b), gy, needs), None, None, None)
        units, nseg, seg, elem, groups = ctx.spec
        xc = x.contiguous()
        gc = gy.to(xc.dtype).contiguous()
        wf = _f32(w)
        gx = torch.empty_like(xc)
        nparam = nseg * seg if elem else nseg * groups
        need_p = (w is not None and needs[1]) or (b is not None and needs[2])
        dg = torch.empty(nparam, dtype=torch.float32) if need_p else None
        db = torch.empty(nparam, dtype=torch.float32) if need_p else None
        _lib().norm(True, xc.dtype == torch.bfloat16, xc.data_ptr(), gc.data_ptr(), _ptr(wf), 0, gx.data_ptr(),
                    mean.data_ptr(), rstd.data_ptr(), _ptr(dg), _ptr(db), units, nseg, seg, elem, groups, ctx.eps)
        dw = dg.reshape(w.shape).to(w.dtype) if (w is not None and needs[1]) else None
        dbias = db.reshape(b.shape).to(b.dtype) if (b is not None and needs[2]) else None
        return gx, dw, dbias, None, None, None


def layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5):
    if not available() or not _ok(x, "layer"):
        return None
    shape = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
    n = len(shape)
    if n == 0 or n > x.dim() or tuple(x.shape[x.dim() - n:]) != shape:
        return None
    D = math.prod(shape)
    if D < 1 or any(p is not None and (tuple(p.shape) != shape or p.device.type != "cpu") for p in (weight, bias)):
        return None

    def ref(x_, w_, b_, e_):
        return F.layer_norm(x_, shape, w_, b_, e_)
    return _Norm.apply(x, weight, bias, float(eps), (x.numel() // D, 1, D, True, 1), ref)


def group_norm(x, num_groups, weight=None, bias=None, eps=1e-5):
    if not available() or not _ok(x, "group") or x.dim() < 2 or num_groups < 1:
        return None
    N, C = x.shape[:2]
    if C % num_groups or any(p is not None and (tuple(p.shape) != (C,) or p.device.type != "cpu")
                             for p in (weight, bias)):
        return None
    spatial = math.prod(x.shape[2:])

    def ref(x_, w_, b_, e_):
        return F.group_norm(x_, num_groups, w_, b_, e_)
    return _Norm.apply(x, weight, bias, float(eps), (N * num_groups, C // num_groups, spatial, False, num_groups),
                       ref)


def instance_norm(x, running_mean=None, running_var=None, weight=None, bias=None, use_input_stats=True,
                  momentum=0.1, eps=1e-5):
    if running_mean is not None or running_var is not None or not use_input_stats or x.dim() < 3 \
            or math.prod(x.shape[2:]) < 2:
        return None
    return group_norm(x, x.shape[1], weight, bias, eps)


# ---------------------------------------------------------------------------------------
# softmax / log-softmax over the last dim
# ---------------------------------------------------------------------------------------
class _Softmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, log):
        xc = x.contiguous()
        y = torch.empty_like(xc)
        D = xc.shape[-1]
        _lib().softmax_op(LOG_SOFTMAX if log else SOFTMAX, xc.dtype == torch.bfloat16, xc.data_ptr(), 0,
                          y.data_ptr(), rows=xc.numel() // D, D=D)
        ctx.save_for_backward(x, y)          # y: the backward only needs the output
        ctx.log = log
        return y

    @staticmethod
    def backward(ctx, gy):
        x, y = ctx.saved_tensors
        if torch.is_grad_enabled():
            fn = torch.log_softmax if ctx.log else torch.softmax
            return (*_double_backward(lambda: fn(x, -1), (x,), gy, (True,)), None)
        gc = gy.to(y.dtype).contiguous()
        gx = torch.empty_like(y)
        D = y.shape[-1]
        _lib().softmax_op(LOG_SOFTMAX_BWD if ctx.log else SOFTMAX_BWD, y.dtype == torch.bfloat16, y.data_ptr(),
                          gc.data_ptr(), gx.data_ptr(), rows=y.numel() // D, D=D)
        return gx, None


def _softmax(x, dim, dtype, log):
    if not available() or dim is None or x.dim() == 0 or dim not in (-1, x.dim() - 1):
        return None
    if dtype is not None:
        if dtype not in _DTYPES:
            return None
        x = x.to(dtype)
    if not _ok(x, "log_softmax" if log else "softmax") or x.shape[-1] < 1:
        return None
    return _Softmax.apply(x, log)


def softmax(x, dim=-1, dtype=None):
    return _softmax(x, dim, dtype, False)


def log_softmax(x, dim=-1, dtype=None):
    return _softmax(x, dim, dtype, True)


# ---------------------------------------------------------------------------------------
# cross-entropy with class-index targets
# ---------------------------------------------------------------------------------------
class _CrossEntropy(torch.autograd.Function):
    """logits (rows, C) -> mean / sum / per-row loss."""

    @staticmethod
    def forward(ctx, logits, target, ignore_index, smooth, reduction):
        x = logits.contiguous()
        rows, D = x.shape
        loss = torch.empty(rows, dtype=torch.float32)
        lse = torch.empty(rows, dtype=torch.float32)
        bad = _lib().softmax_op(CE_FWD, x.dtype == torch.bfloat16, x.data_ptr(), 0, 0, target=target.data_ptr(),
                                loss=loss.data_ptr(), lse=lse.data_ptr(), rows=rows, D=D, ignore=ignore_index,
                                smooth=smooth)
        if bad:
            raise IndexError("cross_entropy: a target is out of range")
        count = int((target != ignore_index).sum()) if reduction == "mean" else 0
        ctx.save_for_backward(logits, target, lse)
        ctx.args = (ignore_index, smooth, reduction, count)
        if reduction == "none":
            return loss.to(x.dtype)
        total = loss.sum(dtype=torch.float64)
        if reduction == "mean":
            total = total / count if count else total * float("nan")
        return total.to(x.dtype)

    @staticmethod
    def backward(ctx, gl):
        logits, target, lse = ctx.saved_tensors
        ignore_index, smooth, reduction, count = ctx.args
        if torch.is_grad_enabled():
            def ref():
                return F.cross_entropy(logits, target, ignore_index=ignore_index, label_smoothing=smooth,
                                       reduction=reduction)
            return (*_double_backward(ref, (logits,), gl, (True,)), None, None, None, None)
        x = logits.contiguous()
        rows, D = x.shape
        if reduction == "none":
            scale = gl.to(torch.float32).contiguous()
        else:
            s = gl.item()
            if reduction == "mean":
                s = s / count if count else 0.0
            scale = torch.full((rows,), s, dtype=torch.float32)
        gx = torch.empty_like(x)
        _lib().softmax_op(CE_BWD, x.dtype == torch.bfloat16, x.data_ptr(), 0, gx.data_ptr(), target=target.data_ptr(),
                          scale=scale.data_ptr(), lse=lse.data_ptr(), rows=rows, D=D, ignore=ignore_index,
                          smooth=smooth)
        return gx, None, None, None, None


def cross_entropy(input, target, weight=None, size_average=None, ignore_index=-100, reduce=None, reduction="mean",
                  label_smoothing=0.0):
    if (weight is not None or size_average is not None or reduce is not None or reduction not in ("mean", "sum", "none")
            or not isinstance(target, torch.Tensor) or target.dtype != torch.int64 or target.device.type != "cpu"
            or not available() or not _ok(input, "cross_entropy") or input.dim() < 1):
        return None
    if input.dim() == 1:                     # a single sample, (C,)
        if target.dim() != 0:
            return None
        x, spatial = input.unsqueeze(0), None
    else:                                    # (N, C) or (N, C, d1, d2 ...) with targets (N, d1, d2 ...)
        if target.dim() != input.dim() - 1 or target.shape != input.shape[:1] + input.shape[2:]:
            return None
        spatial = target.shape
        x = input if input.dim() == 2 else input.movedim(1, -1).reshape(-1, input.shape[1])
    t = target.reshape(-1).contiguous()
    out = _CrossEntropy.apply(x, t, int(ignore_index), float(label_smoothing), reduction)
    if reduction == "none":
        return out.reshape(spatial) if spatial is not None else out.reshape(())
    return out


# ---------------------------------------------------------------------------------------
# attention softmax: softmax(scale * scores + mask), causal without a mask tensor
# ---------------------------------------------------------------------------------------
class _AttentionSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, mask, scale, causal, out_dtype):
        s = scores.contiguous()
        B, L, S = s.shape
        p = torch.empty((B, L, S), dtype=out_dtype)
        kind, mp, msb, msl = 0, 0, 0, 0
        if mask is not None:
            kind = 2 if mask.dtype == torch.bool else 1
            mp, msb, msl = mask.data_ptr(), mask.stride(0), mask.stride(1)
        _lib().attention_softmax(False, out_dtype == torch.bfloat16, s.data_ptr(), 0, 0, mp, kind, msb, msl,
                                 p.data_ptr(), 0, B, L, S, scale, causal)
        ctx.save_for_backward(p)
        ctx.scale = scale
        return p

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, gp):
        (p,) = ctx.saved_tensors
        B, L, S = p.shape
        gc = gp.to(p.dtype).contiguous()
        ds = torch.empty((B, L, S), dtype=torch.float32)
        _lib().attention_softmax(True, p.dtype == torch.bfloat16, 0, p.data_ptr(), gc.data_ptr(), 0, 0, 0, 0, 0,
                                 ds.data_ptr(), B, L, S, ctx.scale, False)
        return ds, None, None, None, None


def attention_softmax(scores, mask, scale, causal, out_dtype):
    """scores (B, L, S) fp32; mask None or broadcastable to (B, L, S) (bool: True = attend; float: added).
    A mask that requires grad is not supported (returns None)."""
    if (not available() or scores.dtype != torch.float32 or scores.dim() != 3 or out_dtype not in _DTYPES
            or not _ok(scores, "attention")):
        return None
    if mask is not None:
        if mask.requires_grad or (mask.dtype != torch.bool and not mask.is_floating_point()):
            return None
        m = mask if mask.dtype == torch.bool else mask.to(torch.float32)
        m = m.expand(scores.shape) if m.dim() <= 3 else None
        if m is None:
            return None
        if m.stride(2) != 1:                 # broadcast along the last dim: materialize that dim only
            m = m.contiguous()
        mask = m
    return _AttentionSoftmax.apply(scores, mask, float(scale), bool(causal), out_dtype)


# ---------------------------------------------------------------------------------------
# drop-in modules (what convert() installs)
# ---------------------------------------------------------------------------------------
class NPULayerNorm(torch.nn.LayerNorm):
    def forward(self, x):
        y = layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        return y if y is not None else super().forward(x)


class NPUGroupNorm(torch.nn.GroupNorm):
    def forward(self, x):
        y = group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
        return y if y is not None else super().forward(x)


class NPUCrossEntropyLoss(torch.nn.CrossEntropyLoss):
    def forward(self, input, target):
        y = cross_entropy(input, target, self.weight, None, self.ignore_index, None, self.reduction,
                          self.label_smoothing)
        return y if y is not None else super().forward(input, target)
