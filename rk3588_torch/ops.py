"""NPU-backed matmul primitives.

All NPU work goes through one custom op, ``torch.ops.rknpu.mm`` (2-D or batched 3-D
a @ b), registered with ``torch.library`` so it works with autograd and torch.compile.
Its backward is two more rknpu.mm calls (dA = dC @ B^T, dB = A^T @ dC); transposes are
passed to the NPU as strides, never copied.

Every call is guarded so that training can't be broken by the NPU:
  * small GEMMs (below a calibrated size) run on the CPU, where they are faster;
  * each new (shape, layout, precision) is checked against a CPU reference on a few
    rows the first time it is seen; a mismatch pins that shape to the CPU;
  * non-finite NPU output with finite inputs is recomputed on the CPU;
  * NPU errors fall back to the CPU, and after repeated errors the NPU is disabled.
"""
import math
import string
import os
import threading
import time
import warnings
from typing import Optional

import torch

from . import im2col, norm, tensorops, wcache
from ._lib import (PRECISIONS, SRC_BF16, SRC_F16, SRC_F32, NonFiniteInput, UnsupportedShape, default_npu,
                   npu_available)

# ---------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------
# Below this many multiply-adds the CPU wins. None = use the calibrated value (see
# calibrate.py) or 8e6; an integer (or RKNPU_MIN_MACS) forces a fixed threshold.
MIN_MACS = int(os.environ["RKNPU_MIN_MACS"]) if os.environ.get("RKNPU_MIN_MACS") else None
DEFAULT_MIN_MACS = 8_000_000

# "first" (default): verify each new shape once; "always": every call; "off".
VERIFY = os.environ.get("RKNPU_VERIFY", "first")
# relative error allowed when checking an NPU result against the CPU, per precision
VERIFY_TOL = {"fp16": 5e-3, "fp16_out16": 5e-3, "bf16": 3e-2, "int8": 8e-2, "fp16x3": 1e-4}
MAX_FAILURES = int(os.environ.get("RKNPU_MAX_FAILURES", "3"))
# The NPU does not propagate inf/nan: a non-finite input element yields *finite* garbage in its
# row (every precision, and convolutions), which would hide a diverging run or a NaN gradient.
# So the library checks operands while it packs them (and results while it unpacks them), and a call
# with a non-finite operand is computed on the CPU.
CHECK_FINITE = os.environ.get("RKNPU_CHECK_FINITE", "1") not in ("0", "false", "no")

# bf16/fp16 operands are packed for the NPU straight from their own 16-bit data (no fp32 copy). A pair whose
# packed form would still be bigger than this many MB (an LLM's 150k-row embedding / lm_head, a huge logits
# gradient) is processed in pieces, so one op never pins a huge NPU buffer on a 4 GB board and the CPU fallback
# never makes a gigabyte-sized fp32 temporary. 0 disables the split.
CONVERT_MB = int(os.environ.get("RKNPU_CONVERT_MB", "128"))
# First-use check of a new shape: a weight with more than VERIFY_MAX_ELEMS elements is checked on a strided
# subset of VERIFY_COLS output columns (covering every tile) instead of converting all of it to fp64.
VERIFY_MAX_ELEMS = 8_000_000
VERIFY_COLS = 4096
VERIFY_CHUNK_ELEMS = 4_000_000

_CACHEABLE = (torch.float32, torch.bfloat16, torch.float16)      # also the dtypes the NPU path accepts

_precision = os.environ.get("RKNPU_PRECISION", "fp16")
if _precision not in PRECISIONS:
    raise ValueError(f"RKNPU_PRECISION={_precision!r}; choose from {sorted(PRECISIONS)}")

_enabled = os.environ.get("RKNPU_DISABLE", "0") not in ("1", "true", "yes")
_verified = {}           # shape key -> True (ok) / False (pinned to CPU)
_failures = 0
_warned = set()
_lock = threading.Lock()
if hasattr(os, "register_at_fork"):                 # a child must not inherit a lock another thread was holding
    os.register_at_fork(after_in_child=lambda: globals().update(_lock=threading.Lock()))

_stats = {"npu_calls": 0, "cpu_calls": 0, "npu_macs": 0, "cpu_macs": 0, "npu_time": 0.0, "cpu_time": 0.0,
          "fallbacks": 0, "verified_shapes": 0, "rejected_shapes": 0}


def set_precision(name):
    """Select the NPU GEMM precision for subsequent calls. Returns the previous one."""
    global _precision
    if name not in PRECISIONS:
        raise ValueError(f"unknown precision {name!r}; choose from {sorted(PRECISIONS)}")
    prev, _precision = _precision, name
    return prev


def get_precision():
    return _precision


def set_enabled(flag):
    """Turn NPU offload on/off for this process (off = everything on the CPU)."""
    global _enabled
    _enabled = bool(flag)


def is_enabled():
    return _enabled and npu_available()


def stats(reset=False):
    out = dict(_stats)
    if reset:
        for k in _stats:
            _stats[k] = 0.0 if isinstance(_stats[k], float) else 0
    return out


def reset_verification():
    """Forget which shapes were verified (they will be checked again on next use)."""
    _verified.clear()


def _warn_once(key, msg):
    if key not in _warned:
        _warned.add(key)
        warnings.warn("rk3588_torch: " + msg, RuntimeWarning, stacklevel=3)


def threshold(precision=None):
    """Smallest GEMM (in multiply-adds) that is sent to the NPU."""
    if MIN_MACS is not None:
        return MIN_MACS
    from .calibrate import cached_threshold
    t = cached_threshold(precision or _precision)
    return DEFAULT_MIN_MACS if t is None else t


def _usable(*ts):
    for t in ts:
        if not t.is_cpu or t.dtype not in _CACHEABLE:
            return False
        st = t.stride()
        if st and min(st) < 0:
            return False
    return True


def _as_f32(t):
    return t if t.dtype == torch.float32 else t.float()


_SRC = {torch.float32: SRC_F32, torch.float16: SRC_F16, torch.bfloat16: SRC_BF16}
# set by _npu_gemm / _npu_conv: whether the library saw a non-finite value in the result (None: not reported)
_last = threading.local()


# ---------------------------------------------------------------------------------------
# The guarded GEMM
# ---------------------------------------------------------------------------------------
def _epilogue(out, bias, relu):
    if bias is not None:
        out = out + _as_f32(bias)
    return torch.relu(out) if relu else out


def _cpu_gemm(a, b, bias=None, relu=False):
    t0 = time.perf_counter()
    out = _epilogue(_as_f32(a) @ _as_f32(b), bias, relu)
    _stats["cpu_time"] += time.perf_counter() - t0
    _stats["cpu_calls"] += 1
    _stats["cpu_macs"] += out.numel() * a.shape[-1]
    return out


def _npu_gemm(a, b, precision, bias=None, relu=False, wkey=0):
    """a: (M,K) or (B,M,K); b: (K,N) or (B,K,N); returns fp32 (M,N) / (B,M,N), with the
    epilogue relu?(. + bias[n]) applied by the library."""
    if bias is not None:
        bias = _as_f32(bias).contiguous()
    batched = a.dim() == 3
    if not batched:
        a, b = a.unsqueeze(0), b.unsqueeze(0)
    Bt, M, K = a.shape
    N = b.shape[2]
    # broadcast batch (stride 0) is supported; broadcast inside a matrix is not
    if a.stride(1) == 0 or a.stride(2) == 0:
        a = a.contiguous()
    if b.stride(1) == 0 or b.stride(2) == 0:
        b = b.contiguous()
    out = torch.empty((Bt, M, N), dtype=torch.float32)
    t0 = time.perf_counter()
    with torch.profiler.record_function("rknpu::gemm"):
        bad = default_npu().gemm(Bt, M, N, K, a.data_ptr(), a.stride(0) if Bt > 1 else 0, a.stride(1), a.stride(2),
                                 b.data_ptr(), b.stride(0) if Bt > 1 else 0, b.stride(1), b.stride(2),
                                 out.data_ptr(), M * N, N, False, precision,
                                 bias_ptr=bias.data_ptr() if bias is not None else 0, relu=relu, wkey=wkey,
                                 src=(_SRC[a.dtype], _SRC[b.dtype]), check_finite=CHECK_FINITE)
    _last.out_bad = bad if CHECK_FINITE else None
    _stats["npu_time"] += time.perf_counter() - t0
    _stats["npu_calls"] += 1
    _stats["npu_macs"] += Bt * M * N * K
    return out if batched else out[0]


def _all_finite(t):
    """One pass instead of isfinite().all()'s four: any NaN/inf makes the sum non-finite (float16/bfloat16
    are summed in fp32, without a copy). Only if the sum is non-finite (which a huge-but-finite sum could
    also cause) do the exact check."""
    s = t.sum() if t.dtype == torch.float32 else t.sum(dtype=torch.float32)
    if math.isfinite(s.item()):
        return True
    return bool(torch.isfinite(t).all())


def _check_sample(a, b, out, precision, bias=None, relu=False):
    """Compare a few rows of the NPU result with an fp64 CPU reference. The reference is built in column
    chunks (never an fp64 copy of the whole weight: a 150k x 896 lm_head would need over 1 GB), and for a
    very large weight only on a strided subset of the output columns."""
    if a.dim() == 3:   # first and last batch element, each on its own
        return all(_check_sample(a[i], b[i] if b.dim() == 3 else b, out[i], precision, bias, relu)
                   for i in sorted({0, a.shape[0] - 1}))
    M, (K, N) = a.shape[0], b.shape
    idx = torch.unique(torch.linspace(0, M - 1, min(8, M)).round().long())
    ai = a[idx].double()
    if K * N > VERIFY_MAX_ELEMS and N > VERIFY_COLS:
        cols = torch.unique(torch.linspace(0, N - 1, VERIFY_COLS).round().long())
        ref = ai @ b[:, cols].double()
        got = out[idx][:, cols].double()
        bias_d = None if bias is None else bias[cols].double()
    else:
        step = max(VERIFY_CHUNK_ELEMS // max(K, 1), 1)
        ref = torch.cat([ai @ b[:, n0:n0 + step].double() for n0 in range(0, N, step)], 1)
        got = out[idx].double()
        bias_d = None if bias is None else bias.double()
    if bias_d is not None:
        ref = ref + bias_d
    if relu:
        ref = ref.clamp_min(0)
    den = ref.norm().item()
    if den == 0.0 or not math.isfinite(den):
        return True
    err = (got - ref).norm().item() / den
    return err <= VERIFY_TOL[precision]


def _convert_bytes(a, b):
    """Bytes of the packed 16-bit form of the bf16/fp16 operands (what CONVERT_MB bounds)."""
    return 2 * ((a.numel() if a.dtype != torch.float32 else 0) + (b.numel() if b.dtype != torch.float32 else 0))


def _gemm_split(a, b, precision, bias, relu):
    """Split a GEMM whose low-precision operands are huge, along the dimension that
    shrinks the biggest one (N or M, else K, which accumulates). Each half goes back through gemm(), so
    it splits again if still too big. The pieces are not weight-cached (they are views of a weight that
    is too big to cache anyway) and are verified by their own shapes. Returns None if it can't split."""
    if a.dim() == 3:
        if a.shape[0] > 1:
            h = a.shape[0] // 2
            return torch.cat([gemm(a[:h], b[:h], precision, bias, relu), gemm(a[h:], b[h:], precision, bias, relu)])
        return gemm(a[0], b[0], precision, bias, relu).unsqueeze(0)
    M, K = a.shape
    N = b.shape[1]
    ca = a.numel() if a.dtype != torch.float32 else 0
    cb = b.numel() if b.dtype != torch.float32 else 0
    dims = [("n", N), ("k", K)] if cb >= ca else [("m", M), ("k", K)]
    dims.sort(key=lambda d: -d[1])
    for name, size in dims:
        if size < 2:
            continue
        h = size // 2
        if name == "m":
            return torch.cat([gemm(a[:h], b, precision, bias, relu), gemm(a[h:], b, precision, bias, relu)], 0)
        if name == "n":
            bl = None if bias is None else bias[:h]
            br = None if bias is None else bias[h:]
            return torch.cat([gemm(a, b[:, :h], precision, bl, relu), gemm(a, b[:, h:], precision, br, relu)], 1)
        part = gemm(a[:, :h], b[:h], precision) + gemm(a[:, h:], b[h:], precision)
        return _epilogue(part, bias, relu)
    return None


def gemm(a, b, precision=None, bias=None, relu=False, cache_b=None):
    """Guarded relu?(a @ b + bias) (2-D, or 3-D batched with equal batch), fp32 result.
    bias: optional (N,) added to every row; cache_b: a tag naming b as a weight operand,
    which lets the packed-weight cache (wcache.py) keep its converted form between calls."""
    global _failures, _enabled
    precision = precision or _precision
    if CONVERT_MB and a.dim() in (2, 3) and _convert_bytes(a, b) > CONVERT_MB << 20:
        out = _gemm_split(a, b, precision, bias, relu)
        if out is not None:
            return out
    macs = a.numel() // a.shape[-1] * b.shape[-1] * a.shape[-1] if a.dim() == 2 else \
        a.shape[0] * a.shape[1] * b.shape[-1] * a.shape[2]
    if (not _enabled or macs < threshold(precision) or not _usable(a, b) or not npu_available()
            or (bias is not None and not _usable(bias))):
        return _cpu_gemm(a, b, bias, relu)
    key = (a.dim(), tuple(a.shape), tuple(b.shape), precision, a.stride(-1) == 1, b.stride(-1) == 1,
           a.dtype, b.dtype)
    status = _verified.get(key)
    if status is False:
        return _cpu_gemm(a, b, bias, relu)
    # a and b are checked by the library while it packs them; the bias is a short vector
    if CHECK_FINITE and bias is not None and not _all_finite(bias):
        return _cpu_gemm(a, b, bias, relu)
    # fp32, bf16 and fp16 weights are all cacheable
    wkey = 0
    if cache_b and b.dim() == 2 and b.dtype in _CACHEABLE and precision != "fp16x3":
        wkey = wcache.lookup(b, cache_b)[0]
    _last.out_bad = None
    try:
        out = _npu_gemm(a, b, precision, bias, relu, wkey)
    except NonFiniteInput:
        if wkey:
            wcache.discard(wkey)
        return _cpu_gemm(a, b, bias, relu)
    except UnsupportedShape as e:       # no NPU tiling: the CPU takes this shape from now on
        _verified[key] = False
        _warn_once(("unsupported", key), f"{e}; using the CPU for this shape")
        return _cpu_gemm(a, b, bias, relu)
    except (RuntimeError, OSError) as e:
        with _lock:
            _failures += 1
            _stats["fallbacks"] += 1
            if _failures >= MAX_FAILURES:
                _enabled = False
                _warn_once("disabled", f"NPU failed {_failures} times (last: {e}); continuing on the CPU only")
            else:
                _warn_once("fail", f"NPU GEMM failed ({e}); this call ran on the CPU")
        return _cpu_gemm(a, b, bias, relu)
    bad = _last.out_bad
    if bad is None:
        bad = not _all_finite(out)
    if bad:
        if _all_finite(a) and _all_finite(b) and (bias is None or _all_finite(bias)):
            _verified[key] = False
            _stats["rejected_shapes"] += 1
            _stats["fallbacks"] += 1
            _warn_once(("nonfinite", key), f"non-finite NPU output for shape {key[1]}x{key[2]} ({precision}); "
                                           "using the CPU for it")
            return _cpu_gemm(a, b, bias, relu)
        # non-finite inputs (only reachable with RKNPU_CHECK_FINITE=0): the NPU mangles inf/nan,
        # so let the CPU produce PyTorch's exact result
        return _cpu_gemm(a, b, bias, relu)
    if VERIFY == "always" or (VERIFY == "first" and status is None):
        ok = _check_sample(a, b, out, precision, bias, relu)
        _verified[key] = ok
        if ok:
            _stats["verified_shapes"] += 1
        else:
            _stats["rejected_shapes"] += 1
            _stats["fallbacks"] += 1
            _warn_once(("mismatch", key), f"NPU result for shape {key[1]}x{key[2]} ({precision}) didn't match "
                                          "the CPU check; using the CPU for that shape")
            return _cpu_gemm(a, b, bias, relu)
    return out


# ---------------------------------------------------------------------------------------
# torch.library custom ops (autograd + torch.compile)
# ---------------------------------------------------------------------------------------
# torch.ops.rknpu.mm(a, b, precision, cache_b): a @ b. cache_b names b as a weight operand
# ("" = not a weight), which allows the packed-weight cache to keep its NPU form.
@torch.library.custom_op("rknpu::mm", mutates_args=())
def _rknpu_mm(a: torch.Tensor, b: torch.Tensor, precision: str, cache_b: str = "") -> torch.Tensor:
    return gemm(a, b, precision, cache_b=cache_b or None)


@_rknpu_mm.register_fake
def _(a, b, precision, cache_b=""):
    return a.new_empty((*a.shape[:-1], b.shape[-1]), dtype=torch.float32)


def _mm_setup(ctx, inputs, output):
    a, b, precision = inputs[:3]
    ctx.save_for_backward(a, b)
    ctx.precision = precision


def _mm_backward(ctx, g):
    a, b = ctx.saved_tensors
    ga = gb = None
    if ctx.needs_input_grad[0]:
        ga = torch.ops.rknpu.mm(g, b.transpose(-1, -2), ctx.precision).to(a.dtype)   # dA = dC @ B^T
    if ctx.needs_input_grad[1]:
        gb = torch.ops.rknpu.mm(a.transpose(-1, -2), g, ctx.precision).to(b.dtype)   # dB = A^T @ dC
    return ga, gb, None, None


_rknpu_mm.register_autograd(_mm_backward, setup_context=_mm_setup)


# torch.ops.rknpu.linear(x, w, bias, act, precision) = act(x @ w.T + bias), with the bias and
# ReLU applied while the NPU output is unpacked, and dW computed directly in w's layout (going
# through w.t() would hand autograd a transposed gradient, which PyTorch then copies).
@torch.library.custom_op("rknpu::linear", mutates_args=())
def _rknpu_linear(x: torch.Tensor, w: torch.Tensor, bias: Optional[torch.Tensor], act: str,
                  precision: str) -> torch.Tensor:
    return gemm(x, w.t(), precision, bias=bias, relu=act == "relu", cache_b="linear.wT")


@_rknpu_linear.register_fake
def _(x, w, bias, act, precision):
    return x.new_empty((x.shape[0], w.shape[0]), dtype=torch.float32)


def _linear_setup(ctx, inputs, output):
    x, w, bias, act, precision = inputs
    ctx.relu = act == "relu"
    ctx.save_for_backward(x, w, output if ctx.relu else None)
    ctx.precision = precision
    ctx.has_bias = bias is not None
    ctx.bias_dtype = bias.dtype if bias is not None else None


def _linear_backward(ctx, g):
    x, w, y = ctx.saved_tensors
    if ctx.relu:
        g = g * (y > 0)
    gx = gw = gb = None
    if ctx.needs_input_grad[0]:
        gx = torch.ops.rknpu.mm(g, w, ctx.precision, "linear.w").to(x.dtype)       # dX = dY @ W
    if ctx.needs_input_grad[1]:
        gw = torch.ops.rknpu.mm(g.t(), x, ctx.precision).to(w.dtype)                # dW = dY^T @ X, W's layout
    if ctx.has_bias and ctx.needs_input_grad[2]:
        gb = tensorops.sum_rows(g)
        gb = (g.sum(0) if gb is None else gb).to(ctx.bias_dtype)
    return gx, gw, gb, None, None


_rknpu_linear.register_autograd(_linear_backward, setup_context=_linear_setup)


def _out_dtype(*ts):
    dt = ts[0].dtype
    for t in ts[1:]:
        dt = torch.promote_types(dt, t.dtype)
    return dt


# ---------------------------------------------------------------------------------------
# PyTorch-shaped wrappers
# ---------------------------------------------------------------------------------------
def mm_raw(a, b, out=None, accumulate=False, precision=None):
    """C = a @ b for 2-D CPU tensors, guarded, no autograd (kept for tests/benchmarks)."""
    r = gemm(a.detach(), b.detach(), precision)
    if out is None:
        return r
    if accumulate:
        out += r
    else:
        out.copy_(r)
    return out


def matmul2d(a, b):
    return torch.ops.rknpu.mm(a, b, _precision).to(_out_dtype(a, b))


def linear(x, weight, bias=None, act=None):
    """F.linear (optionally followed by ReLU: act="relu") with the matmuls on the NPU and the
    bias / ReLU fused into the NPU output stage."""
    shape = x.shape
    if bias is not None and (bias.dim() != 1 or bias.shape[0] != weight.shape[0]):
        y = torch.ops.rknpu.linear(x.reshape(-1, shape[-1]), weight, None, "none", _precision) + bias
        y = torch.relu(y) if act == "relu" else y
    else:
        y = torch.ops.rknpu.linear(x.reshape(-1, shape[-1]), weight, bias, act or "none", _precision)
    dt = _out_dtype(x, weight) if bias is None else _out_dtype(x, weight, bias)
    return y.to(dt).reshape(*shape[:-1], weight.shape[0])


def bmm(a, b):
    """Batched matmul: all batch elements go to the NPU in one submission."""
    return torch.ops.rknpu.mm(a, b, _precision).to(_out_dtype(a, b))


def matmul(a, b):
    """torch.matmul semantics for the common cases; returns None if unsupported."""
    if a.dim() == 2 and b.dim() == 2:
        return matmul2d(a, b)
    if a.dim() >= 3 and b.dim() == 2:
        lead = a.shape[:-1]
        return matmul2d(a.reshape(-1, a.shape[-1]), b).reshape(*lead, b.shape[-1])
    if a.dim() >= 3 and b.dim() >= 3 and a.shape[:-2] == b.shape[:-2]:
        lead = a.shape[:-2]
        a3 = a.reshape(-1, *a.shape[-2:])
        b3 = b.reshape(-1, *b.shape[-2:])
        return bmm(a3, b3).reshape(*lead, a.shape[-2], b.shape[-1])
    return None


def baddbmm(inp, b1, b2, beta=1, alpha=1):
    y = bmm(b1, b2)
    if alpha != 1:
        y = y * alpha
    if beta == 0:
        return y
    return y + (inp if beta == 1 else inp * beta)


# Where attention (the two batched GEMMs around the softmax) runs. Measured on the board (fp32 tensors, forward +
# backward, causal): PyTorch's fused CPU flash attention beats the NPU path (2 batched GEMMs + CPU softmax, with
# packing and a materialized score matrix) for head dims up to 64 at every length tried (65..1024), by 10-60%;
# with head dim 128 the NPU wins (68 vs 80 ms at 32 heads x 256). "auto" sends attention to the NPU only there;
# the projections around it always go to the NPU. RKNPU_ATTENTION=npu restores the old always-NPU routing.
ATTENTION = os.environ.get("RKNPU_ATTENTION", "auto")


def attention_on_npu(L, S, E):
    if ATTENTION == "npu":
        return True
    if ATTENTION == "cpu":
        return False
    return E >= 128 and L * S * E >= (1 << 22)


def _cpu_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    """PyTorch's own SDPA (fused flash attention on the CPU), in fp32 for bf16/fp16 inputs (the A76 has no bf16
    arithmetic, so PyTorch's low-precision path is many times slower)."""
    from . import attn
    r = attn.sdpa(q, k, v, attn_mask, dropout_p, is_causal, scale, enable_gqa)
    if r is not None:
        return r
    kw = {"scale": scale} if scale is not None else {}
    if enable_gqa:
        kw["enable_gqa"] = True
    lowp = q.dtype in (torch.bfloat16, torch.float16)
    f = (lambda t: t.float() if t is not None and t.is_floating_point() else t) if lowp else (lambda t: t)
    o = torch.nn.functional.scaled_dot_product_attention(f(q), f(k), f(v), attn_mask=f(attn_mask),
                                                         dropout_p=dropout_p, is_causal=is_causal, **kw)
    return o.to(q.dtype) if lowp else o


def scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None,
                                 enable_gqa=False):
    """SDPA as two batched NPU matmuls around a CPU softmax. Returns None if unsupported.
    enable_gqa (grouped-query attention: fewer key/value heads than query heads, as in Llama, Qwen,
    Mistral ...) repeats each key/value head for its group of query heads."""
    if enable_gqa:
        hq, hk = (q.shape[-3], k.shape[-3]) if q.dim() >= 4 and k.dim() >= 4 else (0, 0)
        if hk == 0 or hq % hk or v.shape[-3] != hk:
            return None
        if hq != hk:
            k = k.repeat_interleave(hq // hk, dim=-3)
            v = v.repeat_interleave(hq // hk, dim=-3)
    if q.dim() < 3 or q.shape[:-2] != k.shape[:-2] or k.shape[:-2] != v.shape[:-2]:
        return None
    lead = q.shape[:-2]
    L, E = q.shape[-2:]
    S, Ev = v.shape[-2:]
    q3 = q.reshape(-1, L, E)
    k3 = k.reshape(-1, S, E)
    v3 = v.reshape(-1, S, Ev)
    sc = scale if scale is not None else 1.0 / math.sqrt(E)
    scores = bmm(q3, k3.transpose(1, 2)).float()                                    # (B, L, S), fp32 softmax
    m = attn_mask
    if m is not None and m.dim() > 2:
        m = m.expand(*lead, L, S).reshape(-1, L, S)
    # one fused pass: scale, causal / attention mask and softmax, without building the mask or a second matrix
    attn = norm.attention_softmax(scores, m, sc, is_causal, v.dtype if v.dtype in norm._DTYPES else torch.float32)
    if attn is None:
        attn = _attention_weights(scores, m, sc, is_causal, L, S)
    if dropout_p > 0.0:
        attn = torch.nn.functional.dropout(attn, p=dropout_p)
    out = bmm(attn.to(v.dtype), v3)                                                 # (B, L, Ev)
    return out.reshape(*lead, L, Ev)


def _attention_weights(scores, m, sc, is_causal, L, S):
    """softmax(sc * scores + mask) with PyTorch ops (what the fused kernel doesn't cover)."""
    scores = scores * sc
    if is_causal:
        # same convention as PyTorch: top-left aligned, i.e. tril(diagonal=0) even when L != S
        causal = torch.ones(L, S, dtype=torch.bool).tril(diagonal=0)
        scores = scores.masked_fill(~causal, float("-inf"))
    if m is not None:
        scores = scores.masked_fill(~m, float("-inf")) if m.dtype == torch.bool else scores + m
    return torch.softmax(scores, dim=-1)


def _additive_mask(m, dtype):
    """MultiheadAttention mask -> additive float mask (bool True = position is masked out)."""
    if m is None:
        return None
    if m.dtype == torch.bool:
        return torch.zeros(m.shape, dtype=dtype).masked_fill(m, float("-inf"))
    return m.to(dtype)


def multi_head_attention_forward(query, key, value, embed_dim_to_check, num_heads, in_proj_weight, in_proj_bias,
                                 bias_k, bias_v, add_zero_attn, dropout_p, out_proj_weight, out_proj_bias,
                                 training=True, key_padding_mask=None, need_weights=True, attn_mask=None,
                                 use_separate_proj_weight=False, q_proj_weight=None, k_proj_weight=None,
                                 v_proj_weight=None, static_k=None, static_v=None, average_attn_weights=True,
                                 is_causal=False):
    """F.multi_head_attention_forward (what nn.MultiheadAttention, nn.TransformerEncoder/DecoderLayer and
    nn.Transformer call) with the projections and attention on the NPU.

    npu_mode() sees this function as one opaque call, and PyTorch runs it with the mode switched off, so
    without this the in/out projections and the attention of every nn.Transformer* layer ran on the CPU (half
    the multiply-adds of a ViT). Handles batched inputs with need_weights=False (what the Transformer layers
    pass), packed or separate projection weights, bool/float attn_mask and key_padding_mask, is_causal and
    dropout. Returns None for anything else (need_weights=True, bias_k/v, add_zero_attn, static k/v), which
    then runs on the CPU unchanged."""
    if (query.dim() != 3 or need_weights or bias_k is not None or bias_v is not None or add_zero_attn
            or static_k is not None or static_v is not None):
        return None
    L, N, E = query.shape
    S = key.shape[0]
    H = num_heads
    if E != embed_dim_to_check or E % H:
        return None
    hd = E // H
    if not use_separate_proj_weight:
        if in_proj_weight is None:
            return None
        if query is key and key is value:          # self-attention: one GEMM for q, k and v
            q, k, v = linear(query, in_proj_weight, in_proj_bias).chunk(3, dim=-1)
        else:
            w = in_proj_weight.chunk(3)
            b = in_proj_bias.chunk(3) if in_proj_bias is not None else (None, None, None)
            q = linear(query, w[0], b[0])
            if key is value:
                k, v = linear(key, in_proj_weight[E:], None if in_proj_bias is None else in_proj_bias[E:]).chunk(2, -1)
            else:
                k, v = linear(key, w[1], b[1]), linear(value, w[2], b[2])
    else:
        b = in_proj_bias.chunk(3) if in_proj_bias is not None else (None, None, None)
        q, k, v = linear(query, q_proj_weight, b[0]), linear(key, k_proj_weight, b[1]), linear(value, v_proj_weight, b[2])
    q = q.reshape(L, N, H, hd).permute(1, 2, 0, 3)
    k = k.reshape(S, N, H, hd).permute(1, 2, 0, 3)
    v = v.reshape(S, N, H, hd).permute(1, 2, 0, 3)
    dt = q.dtype if q.is_floating_point() else torch.float32
    mask = None
    if attn_mask is not None:
        am = _additive_mask(attn_mask, dt)
        mask = am.view(N, H, L, S) if am.dim() == 3 else am
        is_causal = False                            # with a mask, is_causal is only a hint
    if key_padding_mask is not None:
        kp = _additive_mask(key_padding_mask, dt).view(N, 1, 1, S)
        mask = kp if mask is None else mask + kp
    sdpa_args = dict(attn_mask=mask, dropout_p=dropout_p if training else 0.0, is_causal=bool(is_causal) and mask is None)
    o = scaled_dot_product_attention(q, k, v, **sdpa_args) if attention_on_npu(L, S, hd) else None
    if o is None:
        o = _cpu_attention(q, k, v, **sdpa_args)
    o = o.permute(2, 0, 1, 3).reshape(L, N, E)
    return linear(o, out_proj_weight, out_proj_bias), None


# ---------------------------------------------------------------------------------------
# einsum: two-operand contractions as one (batched) NPU matmul
# ---------------------------------------------------------------------------------------
def _parse_einsum(eq, nd_a, nd_b):
    eq = eq.replace(" ", "")
    if "..." in eq or "->" not in eq:
        return None
    lhs, out = eq.split("->")
    ins = lhs.split(",")
    if len(ins) != 2:
        return None
    ia, ib = ins
    if len(ia) != nd_a or len(ib) != nd_b or len(set(ia)) != len(ia) or len(set(ib)) != len(ib) \
            or len(set(out)) != len(out) or not set(out) <= set(ia) | set(ib) or not (ia + ib + out).isalpha():
        return None
    return ia, ib, out


def _einsum2(eq, a, b):
    """Two-operand torch.einsum with explicit output and no ellipsis, as permute/reshape + one NPU (batched)
    matmul + permute. Returns None for what it doesn't handle (repeated indices, broadcasting)."""
    p = _parse_einsum(eq, a.dim(), b.dim())
    if p is None:
        return None
    ia, ib, out = p
    size = {}
    for idx, t in ((ia, a), (ib, b)):
        for ch, n in zip(idx, t.shape):
            if size.setdefault(ch, n) != n:
                return None                       # broadcasting (size-1 vs n): leave to the CPU
    batch = [c for c in out if c in ia and c in ib]
    fa = [c for c in out if c in ia and c not in ib]
    fb = [c for c in out if c in ib and c not in ia]
    contr = [c for c in ia if c in ib and c not in out]
    # indices in one operand only and not in the output are summed out first
    sa = [c for c in ia if c not in ib and c not in out]
    sb = [c for c in ib if c not in ia and c not in out]
    if sa:
        a = a.sum(dim=[ia.index(c) for c in sa])
        ia = "".join(c for c in ia if c not in sa)
    if sb:
        b = b.sum(dim=[ib.index(c) for c in sb])
        ib = "".join(c for c in ib if c not in sb)
    prod = lambda cs: math.prod(size[c] for c in cs)  # noqa: E731
    B, M, N, K = prod(batch), prod(fa), prod(fb), prod(contr)
    a3 = a.permute([ia.index(c) for c in batch + fa + contr]).reshape(B, M, K)
    b3 = b.permute([ib.index(c) for c in batch + contr + fb]).reshape(B, K, N)
    y = bmm(a3, b3) if B > 1 else matmul2d(a3[0], b3[0]).unsqueeze(0)
    order = batch + fa + fb
    y = y.reshape([size[c] for c in order]) if order else y.reshape(())
    return y.permute([order.index(c) for c in out])


def _normalize_einsum(eq, shapes):
    """Explicit-output, ellipsis-free form of an einsum equation: ([index string per operand], output string,
    {index: size}). Handles "...", implicit output (alphabetical, like torch) and any operand count; None if the
    equation is malformed, has repeated indices in an operand, or needs broadcasting."""
    eq = eq.replace(" ", "")
    lhs, arrow, out = eq.partition("->")
    ins = lhs.split(",")
    if len(ins) != len(shapes) or any(s.count("...") > 1 for s in ins + [out]):
        return None
    used = {c for s in ins + [out] for c in s.replace("...", "")}
    if not all(c.isalpha() and c.isascii() for c in used):
        return None
    free = [c for c in string.ascii_letters if c not in used]
    nell = 0
    for s, shp in zip(ins, shapes):
        if "..." in s:
            pre, post = s.split("...")
            if len(shp) < len(pre) + len(post):
                return None
            nell = max(nell, len(shp) - len(pre) - len(post))
        elif len(s) != len(shp):
            return None
    if nell > len(free):
        return None
    ell = "".join(free[:nell])
    new = []
    for s, shp in zip(ins, shapes):
        if "..." in s:
            pre, post = s.split("...")
            k = len(shp) - len(pre) - len(post)
            s = pre + ell[nell - k:] + post
        new.append(s)
    if arrow:
        out = out.replace("...", ell)
    else:
        once = sorted(c for c in {c for s in new for c in s} if sum(s.count(c) for s in new) == 1 and c not in ell)
        out = ell + "".join(once)
    size = {}
    for s, shp in zip(new, shapes):
        if len(set(s)) != len(s):
            return None
        for c, n in zip(s, shp):
            if size.setdefault(c, n) != n:
                return None                       # broadcasting (size 1 vs n): leave to the CPU
    if len(set(out)) != len(out) or not set(out) <= set(size):
        return None
    return new, out, size


def einsum(eq, *operands):
    """torch.einsum on the NPU for any number of operands: contracted pairwise, left to right, each pair as one
    (batched) NPU matmul (_einsum2). Handles "...", implicit outputs and summed-out indices. Returns None for
    what it doesn't handle (repeated indices within an operand, broadcasting, a single operand); those stay on
    the CPU."""
    if len(operands) < 2:
        return None
    n = _normalize_einsum(eq, [t.shape for t in operands])
    if n is None:
        return None
    ins, out, _ = n
    cur = list(zip(ins, operands))
    while len(cur) > 1:
        (ia, a), (ib, b), rest = cur[0], cur[1], cur[2:]
        if rest:
            needed = set(out) | {c for idx, _ in rest for c in idx}
            keep = "".join(c for c in dict.fromkeys(ia + ib) if c in needed)
        else:
            keep = out
        r = _einsum2(f"{ia},{ib}->{keep}", a, b)
        if r is None:
            return None
        cur = [(keep, r)] + rest
    return cur[0][1]


def einsum_macs(eq, *operands):
    """Multiply-adds of the contraction (product of every index size; 0 if einsum() won't handle it)."""
    n = _normalize_einsum(eq, [t.shape for t in operands]) if len(operands) >= 2 else None
    return 0 if n is None else math.prod(n[2].values())


# ---------------------------------------------------------------------------------------
# Convolution: native NPU conv (NC1HWC2), guarded like gemm()
# ---------------------------------------------------------------------------------------
def _pair(v):
    return (v, v) if isinstance(v, int) else tuple(v)


def _groups_ok(C, O, groups):
    """Grouped convolutions run as one NPU task chain with every group padded to 32 input /
    16 output channels; worth it only if that padding wastes less than ~8x. Depthwise
    (1 channel per group) stays on the CPU (dwconv.py's NEON kernels): the NPU's fp16 depthwise mode doesn't work."""
    if groups == 1:
        return True
    if C % groups or O % groups:
        return False
    cg, og = C // groups, O // groups
    if cg < 2:
        return False
    eff = (cg / (-(-cg // 32) * 32)) * (og / (-(-og // 16) * 16))
    return eff >= 1 / 8


def conv_supported(x, weight, stride, padding, dilation, groups):
    st, pd, dl = _pair(stride), _pair(padding), _pair(dilation)
    if isinstance(padding, str) or dl != (1, 1) or x.dim() != 4 or weight.dim() != 4:
        return False
    if not _groups_ok(x.shape[1], weight.shape[0], groups) or weight.shape[1] * groups != x.shape[1]:
        return False
    kh, kw = weight.shape[2:]
    # heights below 5 give the NPU a non-positive input surface stride (untested territory)
    return (1 <= st[0] <= 7 and 1 <= st[1] <= 7 and 0 <= pd[0] <= 15 and 0 <= pd[1] <= 15 and kh <= 31 and kw <= 31
            and x.shape[2] + 2 * pd[0] >= kh and x.shape[3] + 2 * pd[1] >= kw and x.shape[3] <= 2047
            and 5 <= x.shape[2] <= 2047)


def _cpu_conv(x, w, st, pd, groups=1, bias=None, relu=False):
    t0 = time.perf_counter()
    out = torch.nn.functional.conv2d(_as_f32(x), _as_f32(w), None if bias is None else _as_f32(bias),
                                     stride=st, padding=pd, groups=groups)
    if relu:
        out = torch.relu(out)
    _stats["cpu_time"] += time.perf_counter() - t0
    _stats["cpu_calls"] += 1
    _stats["cpu_macs"] += out.numel() * w.shape[1] * w.shape[2] * w.shape[3]
    return out


def _npu_conv(x, w, st, pd, precision, groups=1, bias=None, relu=False, wkey=0):
    x = x.contiguous()
    w = w.contiguous()
    if bias is not None:
        bias = _as_f32(bias).contiguous()
    N, C, H, W = x.shape
    O, _, kh, kw = w.shape
    oh = (H + 2 * pd[0] - kh) // st[0] + 1
    ow = (W + 2 * pd[1] - kw) // st[1] + 1
    y = torch.empty((N, O, oh, ow), dtype=torch.float32)
    t0 = time.perf_counter()
    with torch.profiler.record_function("rknpu::conv2d"):
        bad = default_npu().conv2d(N, C, H, W, x.data_ptr(), O, kh, kw, w.data_ptr(), st[0], st[1], pd[0], pd[1],
                                   oh, ow, y.data_ptr(), False, precision, groups=groups,
                                   bias_ptr=bias.data_ptr() if bias is not None else 0, relu=relu, wkey=wkey,
                                   src=(_SRC[x.dtype], _SRC[w.dtype]), check_finite=CHECK_FINITE)
    _last.out_bad = bad if CHECK_FINITE else None
    _stats["npu_time"] += time.perf_counter() - t0
    _stats["npu_calls"] += 1
    _stats["npu_macs"] += y.numel() * w.shape[1] * kh * kw
    return y


def conv(x, w, stride=1, padding=0, precision=None, groups=1, bias=None, relu=False, cache_w=None):
    """Guarded relu?(conv2d(x, w) + bias) (dilation 1), fp32 result. cache_w: tag naming w as a
    weight, letting the packed-weight cache keep its converted form."""
    global _failures, _enabled
    precision = precision or _precision
    if precision not in ("fp16", "bf16"):
        if precision == "fp16x3":
            _warn_once("conv_prec", "convolutions have no fp16x3 path; they run in fp16 (use the CPU for "
                                    "fp32-accurate convolutions)")
        precision = "fp16"                 # the conv path implements fp16 and bf16
    st, pd = _pair(stride), _pair(padding)
    macs = x.shape[0] * w.shape[0] * w.shape[1] * w.shape[2] * w.shape[3] * \
        ((x.shape[2] + 2 * pd[0] - w.shape[2]) // st[0] + 1) * ((x.shape[3] + 2 * pd[1] - w.shape[3]) // st[1] + 1)
    if (not _enabled or macs < threshold(precision) or not _usable(x, w) or not npu_available()
            or not conv_supported(x, w, st, pd, 1, groups) or (bias is not None and not _usable(bias))):
        return _cpu_conv(x, w, st, pd, groups, bias, relu)
    key = ("conv", tuple(x.shape), tuple(w.shape), st, pd, groups, precision, x.dtype, w.dtype)
    status = _verified.get(key)
    if status is False:
        return _cpu_conv(x, w, st, pd, groups, bias, relu)
    if CHECK_FINITE and bias is not None and not _all_finite(bias):
        return _cpu_conv(x, w, st, pd, groups, bias, relu)
    wkey = 0
    if cache_w and w.dtype in _CACHEABLE:
        wkey = wcache.lookup(w, cache_w)[0]
    if max(pd) > HW_PAD_MAX:
        # Hardware erratum: with 2+ rows of zero padding the first output rows of the first 16-kernel group
        # come out wrong now and then (a race at the start of a task: run to run different, never with padding
        # 0 or 1). Padding the input on the CPU and running the NPU unpadded is exact.
        x = torch.nn.functional.pad(x, (pd[1], pd[1], pd[0], pd[0]))
        pd = (0, 0)
    _last.out_bad = None
    try:
        out = _npu_conv(x, w, st, pd, precision, groups, bias, relu, wkey)
    except NonFiniteInput:
        if wkey:
            wcache.discard(wkey)
        return _cpu_conv(x, w, st, pd, groups, bias, relu)
    except UnsupportedShape as e:
        _verified[key] = False
        _warn_once(("unsupported", key), f"{e}; using the CPU for this shape")
        return _cpu_conv(x, w, st, pd, groups, bias, relu)
    except (RuntimeError, OSError) as e:
        with _lock:
            _failures += 1
            _stats["fallbacks"] += 1
            if _failures >= MAX_FAILURES:
                _enabled = False
                _warn_once("disabled", f"NPU failed {_failures} times (last: {e}); continuing on the CPU only")
            else:
                _warn_once("fail", f"NPU conv failed ({e}); this call ran on the CPU")
        return _cpu_conv(x, w, st, pd, groups, bias, relu)
    bad = _last.out_bad
    if bad is None:
        bad = not _all_finite(out)
    if bad or VERIFY == "always" or (VERIFY == "first" and status is None):
        ok = not bad
        if ok:   # check a few output channels of the first, middle and last image against fp64
            O = w.shape[0]
            og = O // groups
            o_idx = torch.unique(torch.linspace(0, O - 1, min(4, O)).round().long())
            n_idx = sorted({0, x.shape[0] // 2, x.shape[0] - 1})
            xs = x[n_idx]
            ref = torch.cat([torch.nn.functional.conv2d(
                xs[:, (o // og) * w.shape[1]:(o // og + 1) * w.shape[1]].double(), w[o:o + 1].double(),
                None if bias is None else bias[o:o + 1].double(), stride=st, padding=pd) for o in o_idx.tolist()], 1)
            if relu:
                ref = ref.clamp_min(0)
            got = out[n_idx][:, o_idx].double()
            # every sampled image must match on its own: an error confined to some images of the batch
            # would be diluted in one norm over all of them
            ok = all(r.norm().item() == 0.0 or (g_ - r).norm().item() / r.norm().item() <= VERIFY_TOL[precision]
                     for g_, r in zip(got, ref))
        if bad and not (_all_finite(x) and _all_finite(w)):
            return _cpu_conv(x, w, st, pd, groups, bias, relu)   # non-finite input: PyTorch's exact result
        _verified[key] = ok
        if not ok:
            _stats["rejected_shapes"] += 1
            _stats["fallbacks"] += 1
            _warn_once(("conv", key), f"NPU conv for {tuple(x.shape)} * {tuple(w.shape)} didn't match the CPU check; "
                                      "using the CPU for it")
            return _cpu_conv(x, w, st, pd, groups, bias, relu)
        _stats["verified_shapes"] += 1
    return out


@torch.library.custom_op("rknpu::conv2d", mutates_args=())
def _rknpu_conv2d(x: torch.Tensor, w: torch.Tensor, bias: Optional[torch.Tensor], stride: list[int],
                  padding: list[int], groups: int, act: str, precision: str, cache_w: str = "") -> torch.Tensor:
    return conv(x, w, stride, padding, precision, groups, bias, act == "relu", cache_w or None)


@_rknpu_conv2d.register_fake
def _(x, w, bias, stride, padding, groups, act, precision, cache_w=""):
    oh = (x.shape[2] + 2 * padding[0] - w.shape[2]) // stride[0] + 1
    ow = (x.shape[3] + 2 * padding[1] - w.shape[3]) // stride[1] + 1
    return x.new_empty((x.shape[0], w.shape[0], oh, ow), dtype=torch.float32)


def _conv_setup(ctx, inputs, output):
    x, w, bias, stride, padding, groups, act, precision = inputs[:8]
    ctx.relu = act == "relu"
    ctx.save_for_backward(x, w, output if ctx.relu else None)
    ctx.stride, ctx.padding, ctx.groups, ctx.precision = list(stride), list(padding), groups, precision
    ctx.has_bias = bias is not None
    ctx.bias_dtype = bias.dtype if bias is not None else None


# Weight gradient of a convolution. dW = dY (O x N*L) @ unfold(X)^T (N*L x C*kh*kw). unfold gives
# (N, C*kh*kw, L); laying it out as one (N*L, C*kh*kw) matrix means a full copy of the im2col matrix (113 MB
# for an 8 x 96 x 64 x 64 3x3 layer: ~45% of a UNet training step), so instead each image's (L x C*kh*kw)
# operand is a transposed *view* and one batched GEMM sums over images. That trades the copy (N*L*CK elements)
# for N partial results (N*O*CK), so it wins when the image has more positions than the layer has output
# channels (measured on the Rock 5B: every layer with L >= 4*O gained 1.2-3.6x, every one with L <= 0.8*O lost,
# down to 0.2x at 512 channels on 7x7 maps) and enough of them (L >= 256) for its own K to keep the NPU busy.
# RKNPU_DW_MODE = auto | copy | batched.
DW_MODE = os.environ.get("RKNPU_DW_MODE", "auto")
DW_MIN_L = int(os.environ.get("RKNPU_DW_MIN_L", "256"))
DW_RATIO = float(os.environ.get("RKNPU_DW_RATIO", "2"))
DW_CHUNK_ELEMS = int(os.environ.get("RKNPU_DW_CHUNK_MB", "32")) * (1 << 20) // 4     # partial dW results per call


# RKNPU_DW_IM2COL = 0 | 1: let the GEMM engine gather the im2col operand straight from x while packing it (no fp32
# unfold matrix) for the batched weight-gradient GEMMs. Off by default: 8-25% faster per GEMM in isolation, but no
# consistent gain in a training step (see docs/12_session4_findings.md).
DW_IM2COL = os.environ.get("RKNPU_DW_IM2COL", "0")
_im2col_bad = set()


def _wgrad_sample_ok(x, g, gw, wshape, st, pd, n=4):
    """Spot-check a few weight-gradient entries against fp64 (error bounded by the sum of |terms|)."""
    O, Cg, kh, kw = wshape
    oh, ow = g.shape[2:]
    xp = torch.nn.functional.pad(x, (pd[1], pd[1], pd[0], pd[0])) if (pd[0] or pd[1]) else x
    gen = torch.Generator().manual_seed(len(_im2col_bad) + oh * ow)
    for _ in range(n):
        o = int(torch.randint(O, (1,), generator=gen)); c = int(torch.randint(Cg, (1,), generator=gen))
        ky = int(torch.randint(kh, (1,), generator=gen)); kx = int(torch.randint(kw, (1,), generator=gen))
        xs = xp[:, c, ky:ky + st[0] * (oh - 1) + 1:st[0], kx:kx + st[1] * (ow - 1) + 1:st[1]].double()
        t = g[:, o].double() * xs
        ref, bound = t.sum().item(), t.abs().sum().item()
        if abs(gw[o, c * kh * kw + ky * kw + kx].item() - ref) > 5e-3 * bound + 1e-30:
            return False
    return True


def _conv_wgrad_im2col(x, g, wshape, st, pd, precision):
    """dW = sum_b g_b @ im2col(x_b)^T with the im2col gathered inside the GEMM engine. None if not applicable."""
    O, Cg, kh, kw = wshape
    N, C, H, W = x.shape
    oh, ow = g.shape[2:]
    L, CK = oh * ow, Cg * kh * kw
    if precision not in ("fp16", "bf16") or x.dtype != torch.float32 or g.dtype != torch.float32:
        return None
    key = (C, H, W, O, kh, kw, st, pd)
    if key in _im2col_bad:
        return None
    xc, gc = x.contiguous(), g.contiguous()
    gm = gc.reshape(N, O, L)
    nb = max(1, min(N, DW_CHUNK_ELEMS // max(1, O * CK)))
    acc = None
    npu = default_npu()
    for i in range(0, N, nb):
        m = min(nb, N - i)
        out = torch.empty((m, O, CK), dtype=torch.float32)
        npu.gemm(m, O, CK, L, gm.data_ptr() + i * O * L * 4, O * L, L, 1, xc.data_ptr() + i * C * H * W * 4,
                 C * H * W, 0, 0, out.data_ptr(), O * CK, CK, False, precision,
                 bgather=(C, H, W, kh, kw, st[0], st[1], pd[0], pd[1], oh, ow))
        part = out.sum(0) if m > 1 else out[0]
        acc = part if acc is None else acc.add_(part)
    _stats["npu_calls"] += 1
    _stats["npu_macs"] += N * O * CK * L
    if VERIFY != "off" and not _wgrad_sample_ok(xc, gc, acc, wshape, st, pd):
        _im2col_bad.add(key)
        warnings.warn("rk3588_torch: implicit-im2col weight gradient failed its check for %s; using unfold" % (key,),
                      RuntimeWarning)
        return None
    return acc.reshape(O, Cg, kh, kw)


def _conv_weight_grad(x, g, wshape, st, pd, G, precision):
    O, Cg, kh, kw = wshape
    N, C = x.shape[:2]
    Og = O // G
    L = g.shape[2] * g.shape[3]
    CK = Cg * kh * kw
    batched = G == 1 and (DW_MODE == "batched" or (DW_MODE == "auto" and L >= DW_MIN_L and L >= DW_RATIO * O))
    if batched and DW_IM2COL not in ("0", "off"):
        gw = _conv_wgrad_im2col(x.float(), g, wshape, st, pd, precision)
        if gw is not None:
            return gw
    nlc = im2col.nlc(x.float(), kh, kw, (1, 1), pd, st) if G == 1 else None            # N*L, C*kh*kw
    cols = None if nlc is not None else torch.nn.functional.unfold(x.float(), (kh, kw), padding=pd, stride=st)
    if G == 1 and (DW_MODE == "batched" or (DW_MODE == "auto" and L >= DW_MIN_L and L >= DW_RATIO * O)):
        gm = g.reshape(N, O, L)
        nb = max(1, min(N, DW_CHUNK_ELEMS // max(1, O * CK)))
        acc = None
        for i in range(0, N, nb):
            cb = nlc.view(N, L, CK)[i:i + nb] if nlc is not None else cols[i:i + nb].transpose(1, 2)
            part = torch.ops.rknpu.mm(gm[i:i + nb], cb, precision).sum(0)
            acc = part if acc is None else acc.add_(part)
        gw = acc
    elif G == 1:
        gm = g.reshape(N, O, L).permute(1, 0, 2).reshape(O, N * L)
        cm = nlc if nlc is not None else cols.permute(0, 2, 1).reshape(N * L, CK)
        gw = torch.ops.rknpu.mm(gm, cm, precision)
    else:
        gm = g.reshape(N, G, Og, L).permute(1, 2, 0, 3).reshape(G, Og, N * L)
        cm = cols.reshape(N, G, CK, L).permute(1, 0, 3, 2).reshape(G, N * L, CK)
        gw = torch.ops.rknpu.mm(gm, cm, precision)
    return gw.reshape(O, Cg, kh, kw)


def _conv_backward(ctx, g):
    x, w, y = ctx.saved_tensors
    (sy, sx), (pt, pl), G = ctx.stride, ctx.padding, ctx.groups
    O, Cg, kh, kw = w.shape
    N, C, H, W = x.shape
    Og = O // G
    if ctx.relu:
        g = g * (y > 0)
    gx = gw = gb = None
    g = g.contiguous()
    if ctx.needs_input_grad[0]:
        if pt <= kh - 1 and pl <= kw - 1:
            # dX = conv(dY dilated by the stride, W rotated 180 deg with in/out swapped per group,
            # pad k-1-p). When the stride doesn't divide the input evenly, the leftover rows/columns
            # (output padding) are zero rows of dY at the bottom/right, not zeros of dX.
            oph = H + 2 * pt - kh - (g.shape[2] - 1) * sy
            opw = W + 2 * pl - kw - (g.shape[3] - 1) * sx
            if sy > 1 or sx > 1 or oph or opw:
                gd = g.new_zeros((N, O, (g.shape[2] - 1) * sy + 1 + oph, (g.shape[3] - 1) * sx + 1 + opw))
                gd[:, :, :(g.shape[2] - 1) * sy + 1:sy, :(g.shape[3] - 1) * sx + 1:sx] = g
            else:
                gd = g
            wr = tensorops.flip_weight(w, G)
            if wr is None:
                wr = w.reshape(G, Og, Cg, kh, kw).transpose(1, 2).reshape(G * Cg, Og, kh, kw).flip(2, 3).contiguous()
            gx = torch.ops.rknpu.conv2d(gd, wr, None, [1, 1], [kh - 1 - pt, kw - 1 - pl], G, "none", ctx.precision)
        else:
            gx = torch.nn.grad.conv2d_input(x.shape, w.float(), g, stride=(sy, sx), padding=(pt, pl), groups=G)
        gx = gx.to(x.dtype)
    if ctx.needs_input_grad[1]:
        gw = _conv_weight_grad(x, g, w.shape, (sy, sx), (pt, pl), G, ctx.precision).to(w.dtype)
    if ctx.has_bias and ctx.needs_input_grad[2]:
        gb = tensorops.sum_nchw(g)
        gb = (g.sum((0, 2, 3)) if gb is None else gb).to(ctx.bias_dtype)
    return gx, gw, gb, None, None, None, None, None, None


_rknpu_conv2d.register_autograd(_conv_backward, setup_context=_conv_setup)


def _conv_pads(padding, kh, kw, dl, st):
    """(top, bottom, left, right) zero padding for an int / pair / "valid" / "same" padding argument,
    or None. "same" puts the odd extra row/column at the bottom/right, like PyTorch."""
    if isinstance(padding, str):
        if padding == "valid":
            return (0, 0, 0, 0)
        if padding == "same" and st == (1, 1):
            th, tw = dl[0] * (kh - 1), dl[1] * (kw - 1)
            return (th // 2, th - th // 2, tw // 2, tw - tw // 2)
        return None
    p = _pair(padding)
    return (p[0], p[0], p[1], p[1])


def _conv_native(x, weight, bias, st, pd, groups, act):
    """One rknpu::conv2d call (symmetric padding pd, dilation 1), or None if the NPU can't take it."""
    if not conv_supported(x, weight, st, pd, 1, groups):
        return None
    return torch.ops.rknpu.conv2d(x, weight, bias, list(st), list(pd), groups, act or "none", _precision, "conv.w")


# RKNPU_SMALL_CONV=1 sends sub-threshold convolutions through the op anyway (testing the NPU path on tiny shapes)
_FORCE_SMALL_CONV = os.environ.get("RKNPU_SMALL_CONV", "0") == "1"
# largest zero padding left to the NPU's own padding logic (see conv(); RKNPU_HW_PAD_MAX overrides)
HW_PAD_MAX = int(os.environ.get("RKNPU_HW_PAD_MAX", "1"))
# im2col fallback: biggest unfolded input (elements) it will build
IM2COL_MAX_ELEMS = int(os.environ.get("RKNPU_IM2COL_MAX_MB", "256")) * (1 << 20) // 4


def _conv_im2col(x, weight, bias, st, pads, dl, groups, act):
    """Convolution as unfold + one NPU GEMM (through rknpu::linear, so the weight is cached and bias/ReLU are
    fused). Used for what the native convolution can't take: feature maps under 5 rows (the deep, wide layers
    of a ResNet at small resolutions), padding over 15, kernels over 31, dilation with other strides. Its
    backward is the GEMM's backward plus F.fold (col2im) on the CPU. Returns None if unsupported."""
    if groups != 1:
        return None
    t, b, l, r = pads
    pad = (t, l)
    if t != b or l != r:
        x = torch.nn.functional.pad(x, (l, r, t, b))
        pad = (0, 0)
    N, C, H, W = x.shape
    O, _, kh, kw = weight.shape
    OH = (H + 2 * pad[0] - dl[0] * (kh - 1) - 1) // st[0] + 1
    OW = (W + 2 * pad[1] - dl[1] * (kw - 1) - 1) // st[1] + 1
    if OH < 1 or OW < 1 or N * OH * OW * C * kh * kw > IM2COL_MAX_ELEMS:
        return None
    if kh == kw == 1 and pad == (0, 0):
        a = x[:, :, ::st[0], ::st[1]][:, :, :OH, :OW].permute(0, 2, 3, 1).reshape(N * OH * OW, C)
    else:
        a = im2col.nlc(x, kh, kw, dl, pad, st)                                                   # N*L, C*kh*kw
        if a is None:
            cols = torch.nn.functional.unfold(x, (kh, kw), dilation=dl, padding=pad, stride=st)  # N, C*kh*kw, L
            a = cols.transpose(1, 2).reshape(N * OH * OW, C * kh * kw)
    y = linear(a, weight.reshape(O, -1), bias, act)                                            # N*L, O
    return y.reshape(N, OH, OW, O).permute(0, 3, 1, 2)


def conv2d(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1, act=None):
    """F.conv2d (optionally followed by ReLU: act="relu") with the convolution (forward and
    backward) on the NPU and bias / ReLU fused into its output stage. Returns None if
    unsupported.

    Besides plain convolutions this handles "same"/"valid" and asymmetric padding (padded on the CPU
    first) and dilated convolutions: a convolution with dilation d is d (or dh*dw) ordinary convolutions,
    one per phase of the input (x[r::d]), so the input is split into its phases, stacked along the batch,
    run as one undilated NPU convolution and interleaved back ("space to batch"). That is exact and does
    no extra multiply-adds. Dilation needs stride 1, or a stride that is a multiple of the dilation."""
    if x.dim() != 4 or weight.dim() != 4:
        return None
    if bias is not None and (bias.dim() != 1 or bias.shape[0] != weight.shape[0]):
        return None
    st, dl = _pair(stride), _pair(dilation)
    kh, kw = weight.shape[2:]
    pads = _conv_pads(padding, kh, kw, dl, st)
    if pads is None or min(pads) < 0:
        return None
    t, b, l, r = pads
    if groups > 1 and groups == x.shape[1] == weight.shape[0] and weight.shape[1] == 1 and dl == (1, 1):
        from . import dwconv               # depthwise: the library's CPU kernels (the NPU mode isn't usable)
        return dwconv.conv2d(x, weight, bias, st, pads, act)
    sym = t == b and l == r and t <= 15 and l <= 15
    N, C, H, W = x.shape
    OH = (H + t + b - dl[0] * (kh - 1) - 1) // st[0] + 1
    OW = (W + l + r - dl[1] * (kw - 1) - 1) // st[1] + 1
    big = OH >= 1 and OW >= 1 and N * weight.shape[0] * weight.shape[1] * kh * kw * OH * OW >= threshold()
    y = None
    if not big and OH >= 1 and OW >= 1 and not _FORCE_SMALL_CONV:
        # Too small for the NPU to pay: leave it to PyTorch's own convolution (oneDNN forward and backward).
        # Running it through the custom op would only swap oneDNN's backward for the library's im2col one.
        return None
    if dl == (1, 1) and sym:
        y = _conv_native(x, weight, bias, st, (t, l), groups, act)
    elif big:
        xp = torch.nn.functional.pad(x, (l, r, t, b)) if any(pads) else x
        if dl == (1, 1):
            y = _conv_native(xp, weight, bias, st, (0, 0), groups, act)
        elif st == (1, 1):
            dh, dw = dl
            Hp, Wp = xp.shape[2:]
            Hm, Wm = -(-Hp // dh), -(-Wp // dw)
            if Hm * dh != Hp or Wm * dw != Wp:
                xp = torch.nn.functional.pad(xp, (0, Wm * dw - Wp, 0, Hm * dh - Hp))
            xs = xp.reshape(N, C, Hm, dh, Wm, dw).permute(3, 5, 0, 1, 2, 4).reshape(dh * dw * N, C, Hm, Wm)
            ys = _conv_native(xs, weight, bias, (1, 1), (0, 0), groups, act)
            if ys is not None:
                Ho, Wo = ys.shape[2:]
                y = ys.reshape(dh, dw, N, -1, Ho, Wo).permute(2, 3, 4, 0, 5, 1).reshape(N, -1, Ho * dh, Wo * dw)
                y = y[:, :, :OH, :OW]
        elif st[0] % dl[0] == 0 and st[1] % dl[1] == 0:
            # only phase 0 of the input is ever read: subsample, then an undilated stride s/d conv
            y = _conv_native(xp[:, :, ::dl[0], ::dl[1]], weight, bias, (st[0] // dl[0], st[1] // dl[1]), (0, 0),
                             groups, act)
            if y is not None:
                y = y[:, :, :OH, :OW]
    if y is None and big:
        y = _conv_im2col(x, weight, bias, st, pads, dl, groups, act)
    if y is None:
        return None
    dt = _out_dtype(x, weight) if bias is None else _out_dtype(x, weight, bias)
    return y.to(dt)


def conv1d(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1, act=None):
    """F.conv1d through the 2-D NPU convolution (height 1). Returns None if unsupported."""
    def one(v):
        return v[0] if isinstance(v, (tuple, list)) else v
    if x.dim() not in (2, 3) or weight.dim() != 3:
        return None
    unbatched = x.dim() == 2
    x3 = x.unsqueeze(0) if unbatched else x
    # the sequence runs along the image height (width 1): the NPU's input surface stride is
    # derived from the height, and a height-1 image would make it negative
    pad2 = padding if isinstance(padding, str) else (one(padding), 0)
    y = conv2d(x3.unsqueeze(3), weight.unsqueeze(3), bias, (one(stride), 1), pad2, (one(dilation), 1), groups, act)
    if y is None:
        return None
    y = y.squeeze(3)
    return y.squeeze(0) if unbatched else y


def _triple(v):
    return tuple(v) if isinstance(v, (tuple, list)) and len(v) == 3 else (v,) * 3 if isinstance(v, int) else None


def conv3d(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    """F.conv3d on the NPU as one 2-D convolution: the kd depth taps of every output slice are stacked along
    the channel axis, (N, C, D, H, W) -> (N * OD, kd * C, H, W), and run against the weight reshaped to
    (O, kd * C, kh, kw). That is exactly the 3-D convolution (same multiply-adds), forward and backward,
    and every 2-D feature of conv2d (padding, stride, dilation, bias) comes along. Costs a kd-times larger
    input copy, so it is only taken while that stays under RKNPU_IM2COL_MAX_MB. Returns None if unsupported
    (groups > 1, "same"/"valid" strings, negative padding)."""
    if x.dim() not in (4, 5) or weight.dim() != 5 or groups != 1 or isinstance(padding, str):
        return None
    st, pd, dl = _triple(stride), _triple(padding), _triple(dilation)
    if st is None or pd is None or dl is None or min(pd) < 0:
        return None
    if bias is not None and (bias.dim() != 1 or bias.shape[0] != weight.shape[0]):
        return None
    unbatched = x.dim() == 4
    x5 = x.unsqueeze(0) if unbatched else x
    N, C, D, H, W = x5.shape
    O, Cw, kd, kh, kw = weight.shape
    if Cw != C:
        return None
    OD = (D + 2 * pd[0] - dl[0] * (kd - 1) - 1) // st[0] + 1
    if OD < 1 or kd * x5.numel() > IM2COL_MAX_ELEMS:
        return None
    xp = torch.nn.functional.pad(x5, (0, 0, 0, 0, pd[0], pd[0])) if pd[0] else x5
    taps = [xp[:, :, i * dl[0]: i * dl[0] + st[0] * (OD - 1) + 1: st[0]] for i in range(kd)]   # each (N, C, OD, H, W)
    xin = (taps[0] if kd == 1 else torch.cat(taps, dim=1)).permute(0, 2, 1, 3, 4).reshape(N * OD, kd * C, H, W)
    w2 = weight.permute(0, 2, 1, 3, 4).reshape(O, kd * C, kh, kw)
    y = conv2d(xin, w2, bias, st[1:], pd[1:], dl[1:], 1)
    if y is None:
        return None
    y = y.reshape(N, OD, O, y.shape[-2], y.shape[-1]).permute(0, 2, 1, 3, 4)
    return y.squeeze(0) if unbatched else y.contiguous()


def conv_transpose2d(x, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1):
    """F.conv_transpose2d on the NPU, as one GEMM per group producing every kernel tap's
    contribution (N*H*W x C) @ (C x O*kh*kw), then a CPU scatter-add of the taps into the
    output (F.fold, i.e. col2im). Unlike convolving the zero-dilated input, this does no
    wasted multiply-adds. kernel == stride without padding needs no scatter at all (a pixel
    shuffle). Returns None if unsupported (dilation, or too small for the NPU)."""
    st, pd, op, dl = _pair(stride), _pair(padding), _pair(output_padding), _pair(dilation)
    if x.dim() != 4 or weight.dim() != 4 or dl != (1, 1) or isinstance(padding, str):
        return None
    N, C, H, W = x.shape
    Cin, Og, kh, kw = weight.shape
    if Cin != C or C % groups or op[0] >= max(st[0], 1) or op[1] >= max(st[1], 1):
        return None
    G, Cg = groups, C // groups
    O = Og * G
    if N * H * W * C * Og * kh * kw < threshold():
        return None
    xm = x.permute(0, 2, 3, 1).reshape(N * H * W, C)
    if G == 1:
        cols = torch.ops.rknpu.mm(xm, weight.reshape(C, O * kh * kw), _precision, "convT.w")   # NHW, O*kh*kw
    else:
        xg = xm.reshape(N * H * W, G, Cg).transpose(0, 1)                                     # G, NHW, Cg
        cols = torch.ops.rknpu.mm(xg, weight.reshape(G, Cg, Og * kh * kw), _precision)        # G, NHW, Og*kh*kw
        cols = cols.transpose(0, 1).reshape(N * H * W, O * kh * kw)
    Ho = (H - 1) * st[0] - 2 * pd[0] + kh + op[0]
    Wo = (W - 1) * st[1] - 2 * pd[1] + kw + op[1]
    if (kh, kw) == st and pd == (0, 0):
        y = cols.reshape(N, H, W, O, kh, kw).permute(0, 3, 1, 4, 2, 5).reshape(N, O, H * kh, W * kw)
        if op != (0, 0):
            y = torch.nn.functional.pad(y, (0, op[1], 0, op[0]))
    else:
        cols = cols.reshape(N, H * W, O * kh * kw).transpose(1, 2)                           # N, O*kh*kw, HW
        y = torch.nn.functional.fold(cols, (Ho, Wo), (kh, kw), padding=pd, stride=st)
    y = y.to(_out_dtype(x, weight))
    if bias is not None:
        y = y + bias.view(1, -1, 1, 1)
    return y


def release():
    """Free the NPU's DMA buffers and the packed-weight cache (re-created on demand)."""
    wcache.clear()
    if npu_available():
        default_npu().release()
