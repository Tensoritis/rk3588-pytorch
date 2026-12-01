"""NEON CPU matmul for small batches (token-by-token LLM decoding, RNN steps, batch-1 inference).

PyTorch's aarch64 builds run F.linear with only a few input rows at under 1 GMAC/s, and bf16 / fp16 weights are
first copied to fp32 on CPUs without bf16 arithmetic (every weight, on every call). The library's kernel
(csrc/rknpu_cpumm.c) reads fp32, bf16 and fp16 weights directly on the big cores.

It is used where no gradient is needed (torch.no_grad() / inference_mode(), or operands that don't require grad)
and the GEMM is too small for the NPU; otherwise everything behaves as before. npu_mode(), enable() and the
modules from convert() use it automatically. RKNPU_CPUMM=0 turns it off; RKNPU_CPUMM_MAX_ROWS overrides the
largest number of rows it takes for fp32 inputs.
"""
import os

import torch

from . import norm

ENABLED = os.environ.get("RKNPU_CPUMM", "1") != "0"
# Largest number of input rows taken, measured on a Rock 5B (bench/bench_cpumm.py). Two layouts:
#   F.linear (x @ w.T): 3-12x faster than PyTorch for one row. In isolation it stays ahead up to 256 rows, but
#   inside a model (kernels alternating with PyTorch's own thread pool) a 256-token LLM prefill was 20% slower
#   with a limit of 256 than with 64, so the limit is 64;
#   a @ b: PyTorch's fp32 path is already good, so only bf16 / fp16 (where it must widen b) with few rows.
MAX_ROWS = int(os.environ.get("RKNPU_CPUMM_MAX_ROWS", "64"))
MAX_ROWS_LOWP = 256
MAX_ROWS_MATMUL_LOWP = 8
MIN_COLS_MATMUL = 1024
MIN_MACS = 2048            # below this the call overhead is larger than anything the kernel saves

_F32, _F16, _BF16 = 0, 1, 2
_TYPES = {torch.float32: _F32, torch.float16: _F16, torch.bfloat16: _BF16}


def _needs_grad(*ts):
    return torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in ts)


def _applies(a, b, bias, max_rows):
    if not ENABLED or a.dtype not in _TYPES or b.dtype != a.dtype or b.dim() != 2 or a.dim() < 2:
        return False
    if a.device.type != "cpu" or b.device.type != "cpu" or a.layout != torch.strided or b.layout != torch.strided:
        return False
    if bias is not None and (bias.dtype != a.dtype or bias.dim() != 1 or bias.shape[0] != b.shape[1]
                             or bias.device.type != "cpu"):
        return False
    if a.shape[-1] != b.shape[0] or _needs_grad(a, b, bias):
        return False
    K, N = b.shape
    M = a.numel() // max(K, 1)
    if M * N * K < MIN_MACS or M > max_rows:
        return False
    if torch.jit.is_tracing() or torch.compiler.is_compiling() or norm._transformed(a) or norm.in_native():
        return False
    if torch.autograd.forward_ad._current_level >= 0:      # forward-mode AD: PyTorch must see the op
        return False
    return available()


def available():
    from ._lib import npu_available
    return npu_available()


def run(a, b, bias=None):
    """a[..., K] @ b[K, N] (+ bias[N]) as fp32, unconditionally (callers check _applies)."""
    from ._lib import default_npu
    K, N = b.shape
    lead = a.shape[:-1]
    a2 = a.detach().reshape(-1, K)
    a2 = a2.float() if a2.dtype != torch.float32 else a2
    if a2.stride(1) != 1 or a2.stride(0) < 0:
        a2 = a2.contiguous()
    b = b.detach()
    # b rows contiguous: C = A @ B (axpy layout); b columns contiguous (F.linear's w.t()): C = A @ w.T (dot layout)
    if b.stride(1) == 1 and b.stride(0) >= 0:
        axpy, bs = 1, b.stride(0)
    elif b.stride(0) == 1 and b.stride(1) >= 0:
        axpy, bs = 0, b.stride(1)
    else:
        b = b.contiguous()
        axpy, bs = 1, N
    if bias is not None:
        bias = bias.detach().to(torch.float32).contiguous()
    M = a2.shape[0]
    out = torch.empty((M, N), dtype=torch.float32)
    default_npu().cpu_matmul(axpy, _TYPES[b.dtype], M, N, K, a2.data_ptr(), a2.stride(0), b.data_ptr(), bs,
                             bias.data_ptr() if bias is not None else 0, out.data_ptr(), N)
    return out.reshape(*lead, N)


def linear(x, weight, bias=None):
    """F.linear(x, weight, bias) on the NEON kernel, or None when it doesn't apply."""
    if weight.dim() != 2 or x.dim() < 1:
        return None
    one = x.dim() == 1
    if one:
        x = x.unsqueeze(0)
    w = weight.t()
    if not _applies(x, w, bias, MAX_ROWS if x.dtype == torch.float32 else MAX_ROWS_LOWP):
        return None
    y = run(x, w, bias)
    y = y.to(x.dtype) if x.dtype != torch.float32 else y
    return y[0] if one else y


def matmul(a, b):
    """a @ b for a of 2 or more dims and a 2-D b, or None when it doesn't apply."""
    if (a.dtype == torch.float32 or b.dim() != 2 or b.shape[1] < MIN_COLS_MATMUL
            or not _applies(a, b, None, MAX_ROWS_MATMUL_LOWP)):
        return None
    y = run(a, b)
    return y.to(a.dtype) if a.dtype != torch.float32 else y
