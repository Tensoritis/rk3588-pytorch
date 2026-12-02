"""ctypes binding for librknpu_gemm.so, plus NPU availability detection."""
import ctypes
import os
import threading
import time
import weakref

_HERE = os.path.dirname(os.path.abspath(__file__))
_instances = weakref.WeakSet()        # every open NPU handle, for _after_fork_in_child
_CANDIDATES = [
    os.environ.get("RKNPU_GEMM_LIB", ""),
    os.path.join(_HERE, "librknpu_gemm.so"),
    os.path.join(_HERE, "..", "csrc", "librknpu_gemm.so"),
]

# Fraction of wall time the NPU path may be busy (NPU job plus the CPU packing around it), 0 < d <= 1.
# Below 1, every NPU call is followed by a pause of busy * (1/d - 1): the board draws less on average and
# gets breathing room between bursts, for supplies that brown out under sustained all-out load
# (RKNPU_DUTY, set_duty()). Pair it with fewer threads (RKNPU_THREADS, torch.set_num_threads).
_duty = min(max(float(os.environ.get("RKNPU_DUTY", "1.0")), 0.05), 1.0)


def set_duty(d):
    """Limit the NPU duty cycle to d (0.05 .. 1.0); returns the previous value."""
    global _duty
    prev, _duty = _duty, min(max(float(d), 0.05), 1.0)
    return prev


def get_duty():
    return _duty


def _throttle(busy_s):
    if _duty < 1.0 and busy_s > 0:
        time.sleep(busy_s * (1.0 / _duty - 1.0))


# precision names -> rk_gemm_ex codes (see csrc/rknpu_gemm.h)
PRECISIONS = {"fp16": 0, "fp16_out16": 1, "int8": 2, "fp16x3": 3, "bf16": 4}
# element types the library reads operands as (rk_set_input_types, RK_SRC_*)
SRC_F32, SRC_F16, SRC_BF16 = 0, 1, 2
_ERR_NONFINITE = -2
_ERR_UNSUPPORTED = -3


class UnsupportedShape(RuntimeError):
    """The library has no NPU tiling for this shape (not a hardware failure)."""


class NonFiniteInput(Exception):
    """A GEMM / convolution operand holds inf or NaN (only raised with check_finite=True). Not an NPU failure:
    the caller computes the op on the CPU, which gives PyTorch's exact inf / NaN result."""


class RkStats(ctypes.Structure):
    _fields_ = [
        ("pack_us", ctypes.c_double),
        ("submit_us", ctypes.c_double),
        ("hw_us", ctypes.c_double),
        ("unpack_us", ctypes.c_double),
        ("total_us", ctypes.c_double),
        ("tasks", ctypes.c_int),
        ("submits", ctypes.c_int),
        ("m_tile", ctypes.c_int),
        ("k_tile", ctypes.c_int),
        ("n_tile", ctypes.c_int),
        ("sync_us", ctypes.c_double),
        ("cache_hits", ctypes.c_int),
        ("waves", ctypes.c_int),
        ("out_nonfinite", ctypes.c_int),
    ]

    def as_dict(self):
        return {f: getattr(self, f) for f, _ in self._fields_}


class RkInfo(ctypes.Structure):
    _fields_ = [
        ("driver_version", ctypes.c_int),
        ("hw_version", ctypes.c_uint32),
        ("iommu", ctypes.c_int),
        ("freq_hz", ctypes.c_uint32),
    ]


def library_path():
    for path in _CANDIDATES:
        if path and os.path.exists(path):
            return os.path.abspath(path)
    return None


def _try_build():
    """In a source checkout on an aarch64 board, build the library on first use."""
    import platform
    import subprocess
    csrc = os.path.join(_HERE, "..", "csrc")
    if platform.machine() not in ("aarch64", "arm64") or not os.path.exists(os.path.join(csrc, "Makefile")):
        return
    try:
        subprocess.run(["make", "-C", csrc, "librknpu_gemm.so"], check=True, capture_output=True, timeout=300)
    except Exception:  # noqa: BLE001
        pass


def _load():
    path = library_path()
    if path is None:
        _try_build()
        path = library_path()
    if path is None:
        raise OSError("librknpu_gemm.so not found (build it with `pip install .` or `make -C csrc`); "
                      "searched: %s" % [p for p in _CANDIDATES if p])
    lib = ctypes.CDLL(path)
    vp, i, i64, fp = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_void_p
    lib.rk_open.argtypes = [ctypes.c_char_p]
    lib.rk_open.restype = vp
    lib.rk_close.argtypes = [vp]
    lib.rk_last_error.argtypes = [vp]
    lib.rk_last_error.restype = ctypes.c_char_p
    lib.rk_set_mode.argtypes = [vp, i]
    lib.rk_set_threads.argtypes = [vp, i]
    lib.rk_set_max_m_tile.argtypes = [vp, i]
    lib.rk_get_stats.argtypes = [vp, ctypes.POINTER(RkStats)]
    lib.rk_eltwise.argtypes = [vp, i, i, vp, vp, vp, vp, vp, vp, ctypes.c_long, ctypes.c_long, ctypes.c_float]
    lib.rk_eltwise.restype = i
    lib.rk_dwconv.argtypes = [vp, i, vp, vp, vp, vp] + [i] * 12
    lib.rk_dwconv.restype = i
    lng, flt = ctypes.c_long, ctypes.c_float
    lib.rk_norm.argtypes = [vp, i, i] + [vp] * 9 + [lng, lng, lng, i, i, flt]
    lib.rk_norm.restype = i
    lib.rk_softmax_op.argtypes = [vp, i, i] + [vp] * 7 + [lng, lng, lng, flt]
    lib.rk_softmax_op.restype = i
    lib.rk_attention_softmax.argtypes = [vp, i, i, vp, vp, vp, vp, i, lng, lng, vp, vp, lng, lng, lng, flt, i]
    lib.rk_attention_softmax.restype = i
    lib.rk_attention.argtypes = [vp, i] + [vp] * 5 + [lng, i, flt] + [vp] * 6 + [lng] * 5
    lib.rk_attention.restype = i
    lib.rk_im2col.argtypes = [vp, i, vp, vp] + [lng] * 14
    lib.rk_im2col.restype = i
    lib.rk_sum_rows.argtypes = [vp, vp, vp, lng, lng]
    lib.rk_sum_rows.restype = i
    lib.rk_sum_nchw.argtypes = [vp, vp, vp, lng, lng, lng]
    lib.rk_sum_nchw.restype = i
    lib.rk_maxpool2d.argtypes = [vp, i, vp, vp, vp] + [lng] * 13
    lib.rk_maxpool2d.restype = i
    lib.rk_wflip.argtypes = [vp, vp, vp] + [lng] * 5
    lib.rk_wflip.restype = i
    lib.rk_cpu_matmul.argtypes = [vp, i, i, lng, lng, lng, vp, lng, vp, lng, vp, vp, lng]
    lib.rk_cpu_matmul.restype = i
    lib.rk_rnn_forward.argtypes = [vp, i, lng, lng, lng, vp, vp, vp, i, vp, vp, vp, vp, vp]
    lib.rk_rnn_forward.restype = i
    lib.rk_rnn_backward.argtypes = [vp, i, lng, lng, lng, vp, vp, vp, vp, vp, i, vp, vp, vp, vp, vp]
    lib.rk_rnn_backward.restype = i
    lib.rk_optim_step.argtypes = [vp, i, i] + [vp] * 10 + [i, i]
    lib.rk_optim_step.restype = i
    lib.rk_batchnorm.argtypes = [vp, i] + [vp] * 12 + [i, i, i, ctypes.c_float]
    lib.rk_batchnorm.restype = i
    lib.rk_gemm_batched.argtypes = [vp, i, i, i, i, i, fp, i64, i64, i64, fp, i64, i64, i64, fp, i64, i64, i]
    lib.rk_gemm_batched.restype = i
    lib.rk_release.argtypes = [vp]
    lib.rk_set_max_buf_mb.argtypes = [vp, i]
    lib.rk_set_input_types.argtypes = [vp, i, i]
    lib.rk_set_check_finite.argtypes = [vp, i]
    lib.rk_set_split.argtypes = [vp, i]
    lib.rk_conv2d.argtypes = [vp, i, i, i, i, i, fp, i, i, i, fp, i, i, i, i, i, i, fp, i]
    lib.rk_conv2d.restype = i
    lib.rk_conv2d_grouped.argtypes = [vp, i, i, i, i, i, fp, i, i, i, fp, i, i, i, i, i, i, fp, i, i]
    lib.rk_conv2d_grouped.restype = i
    lib.rk_set_epilogue.argtypes = [vp, fp, i]
    lib.rk_set_bgather.argtypes = [vp, ctypes.POINTER(ctypes.c_int)]
    lib.rk_set_wcache_key.argtypes = [vp, ctypes.c_uint64]
    lib.rk_wcache_drop.argtypes = [vp, ctypes.c_uint64]
    lib.rk_wcache_clear.argtypes = [vp]
    lib.rk_wcache_bytes.argtypes = [vp]
    lib.rk_wcache_bytes.restype = ctypes.c_size_t
    lib.rk_wcache_entries.argtypes = [vp]
    lib.rk_wcache_entries.restype = i
    lib.rk_set_wcache_mb.argtypes = [vp, i]
    lib.rk_buffer_bytes.argtypes = [vp]
    lib.rk_buffer_bytes.restype = ctypes.c_size_t
    lib.rk_query.argtypes = [vp, ctypes.POINTER(RkInfo)]
    return lib


class NPU:
    """A handle on the NPU. Calls are serialized: the context owns one set of DMA buffers."""

    def __init__(self, device=None):
        self.lib = _load()
        self.ctx = self.lib.rk_open(device.encode() if device else None)
        if not self.ctx:
            raise OSError("could not open the rknpu DRM device (is the rknpu module loaded? "
                          "is this user in the 'video' and 'render' groups?) "
                          "Run `python -m rk3588_torch doctor` for details.")
        self.lock = threading.Lock()
        _instances.add(self)

    def close(self):
        if self.ctx:
            self.lib.rk_close(self.ctx)
            self.ctx = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def eltwise(self, op, bf16, x, g, w, y, aux, dw, rows, D, eps=0.0):
        """Fused CPU element-wise kernel (see rk_eltwise); pointer arguments are ints (0 = NULL)."""
        with self.lock:
            return self.lib.rk_eltwise(self.ctx, int(op), int(bf16), x or None, g or None, w or None, y or None,
                                       aux or None, dw or None, int(rows), int(D), float(eps))

    def _check(self, r, name):
        if r < 0:
            raise RuntimeError(f"rknpu {name} failed: " + self.lib.rk_last_error(self.ctx).decode())
        return r

    def norm(self, backward, bf16, x, dy, gamma, beta, y, mean, rstd, dgamma, dbeta, units, nseg, seg, elem, groups,
             eps):
        """LayerNorm / GroupNorm kernel (see rk_norm); pointer arguments are ints (0 = NULL)."""
        with self.lock:
            self._check(self.lib.rk_norm(self.ctx, int(backward), int(bf16), *(v or None for v in (
                x, dy, gamma, beta, y, mean, rstd, dgamma, dbeta)), int(units), int(nseg), int(seg), int(elem),
                int(groups), float(eps)), "norm")

    def softmax_op(self, op, bf16, x, dy, y, target=0, scale=0, loss=0, lse=0, rows=0, D=0, ignore=-100,
                   smooth=0.0):
        """Softmax / log-softmax / cross-entropy kernels (see rk_softmax_op). Returns 1 if a target is out of range."""
        with self.lock:
            return self._check(self.lib.rk_softmax_op(self.ctx, int(op), int(bf16), *(v or None for v in (
                x, dy, y, target, scale, loss, lse)), int(rows), int(D), int(ignore), float(smooth)), "softmax")

    def attention_softmax(self, backward, bf16, s, p, dp, mask, mask_kind, msb, msl, out, ds, B, L, S, scale, causal):
        with self.lock:
            self._check(self.lib.rk_attention_softmax(
                self.ctx, int(backward), int(bf16), s or None, p or None, dp or None, mask or None, int(mask_kind),
                int(msb), int(msl), out or None, ds or None, int(B), int(L), int(S), float(scale), int(causal)),
                "attention softmax")

    def attention(self, backward, q, k, v, mask, moff, mrs, causal, scale, out, lse, dout, dq, dk, dv, B, L, S, E, Ev):
        """CPU flash attention, forward or backward (see rk_attention); pointer arguments are ints (0 = NULL)."""
        with self.lock:
            self._check(self.lib.rk_attention(
                self.ctx, int(backward), q, k, v, mask or None, moff or None, int(mrs), int(causal), float(scale),
                out, lse, dout or None, dq or None, dk or None, dv or None, int(B), int(L), int(S), int(E), int(Ev)),
                "attention")

    def im2col(self, backward, src, dst, N, C, H, W, kh, kw, sy, sx, pt, pl, dy, dx, OH, OW):
        """Threaded im2col (backward=0: x -> (N*OH*OW, C*kh*kw)) or its adjoint col2im (see rk_im2col)."""
        with self.lock:
            self._check(self.lib.rk_im2col(self.ctx, int(backward), src, dst, N, C, H, W, kh, kw, sy, sx, pt, pl, dy,
                                           dx, OH, OW), "im2col")

    def sum_rows(self, x, out, M, N):
        """out[n] = sum_m x[m, n] for an fp32 (M, N) matrix (see rk_sum_rows)."""
        with self.lock:
            self._check(self.lib.rk_sum_rows(self.ctx, x, out, M, N), "sum rows")

    def sum_nchw(self, x, out, N, C, HW):
        """out[c] = sum of x[:, c] for an fp32 NCHW tensor (see rk_sum_nchw)."""
        with self.lock:
            self._check(self.lib.rk_sum_nchw(self.ctx, x, out, N, C, HW), "sum nchw")

    def maxpool2d(self, backward, src, dst, code, NC, H, W, OH, OW, kh, kw, sy, sx, pt, pl, dly, dlx):
        """max_pool2d forward / backward over NC planes (see rk_maxpool2d)."""
        with self.lock:
            self._check(self.lib.rk_maxpool2d(self.ctx, int(backward), src, dst, code, NC, H, W, OH, OW, kh, kw, sy, sx,
                                              pt, pl, dly, dlx), "maxpool2d")

    def wflip(self, w, out, G, Og, Cg, kh, kw):
        """Backward-data weight: transpose in/out channels per group and flip the taps (see rk_wflip)."""
        with self.lock:
            self._check(self.lib.rk_wflip(self.ctx, w, out, G, Og, Cg, kh, kw), "wflip")

    def cpu_matmul(self, axpy, btype, M, N, K, a, a_stride, b, b_stride, bias, c, c_stride):
        """Small-batch CPU matmul (see rk_cpu_matmul); pointer arguments are ints (0 = NULL)."""
        with self.lock:
            self._check(self.lib.rk_cpu_matmul(self.ctx, axpy, btype, M, N, K, a, a_stride, b, b_stride,
                                               bias or None, c, c_stride), "cpu matmul")

    def rnn_forward(self, cell, T, B, H, xp, w_hh, b_hh, reverse, acts, hs, cs, hns, y):
        with self.lock:
            self._check(self.lib.rk_rnn_forward(self.ctx, int(cell), T, B, H, xp, w_hh, b_hh or None, int(reverse),
                                                acts, hs, cs or None, hns or None, y), "rnn forward")

    def rnn_backward(self, cell, T, B, H, acts, hs, cs, hns, w_hh, reverse, dy, dh, dc, dx, dp):
        with self.lock:
            self._check(self.lib.rk_rnn_backward(self.ctx, int(cell), T, B, H, acts, hs, cs or None, hns or None,
                                                 w_hh, int(reverse), dy or None, dh, dc or None, dx, dp or None),
                        "rnn backward")

    def optim_step(self, kind, n, p, g, s1, s2, sizes, bf16, first, step_size, bc2, hp, nesterov, maximize):
        """Fused SGD / Adam / AdamW step over n tensors (see rk_optim_step); arguments are ctypes arrays."""
        with self.lock:
            self._check(self.lib.rk_optim_step(self.ctx, int(kind), int(n), p, g, s1, s2, sizes, bf16, first,
                                               step_size, bc2, hp, int(nesterov), int(maximize)), "optimizer step")

    def batchnorm(self, op, x, g, gamma, beta, mean_in, rstd_in, y, mean, rstd, var, dgamma, dbeta, N, C, HW, eps):
        """Training-mode BatchNorm kernel (see rk_batchnorm); pointer arguments are ints (0 = NULL)."""
        with self.lock:
            return self.lib.rk_batchnorm(self.ctx, int(op), *(v or None for v in (
                x, g, gamma, beta, mean_in, rstd_in, y, mean, rstd, var, dgamma, dbeta)),
                int(N), int(C), int(HW), float(eps))

    def dwconv(self, op, x, w, dy, out, N, C, H, W, KH, KW, sy, sx, pt, pl, OH, OW):
        """Depthwise conv kernel (see rk_dwconv); pointer arguments are ints (0 = NULL)."""
        with self.lock:
            return self.lib.rk_dwconv(self.ctx, int(op), x or None, w or None, dy or None, out,
                                      *(int(v) for v in (N, C, H, W, KH, KW, sy, sx, pt, pl, OH, OW)))

    def set_mode(self, mode):
        self.lib.rk_set_mode(self.ctx, int(mode))

    def set_threads(self, n):
        self.lib.rk_set_threads(self.ctx, int(n))

    def set_max_m_tile(self, m):
        self.lib.rk_set_max_m_tile(self.ctx, int(m))

    def set_split(self, on):
        """Re-tiling of calls with fewer than three NPU tasks so all three cores get work (RKNPU_SPLIT)."""
        self.lib.rk_set_split(self.ctx, int(bool(on)))

    def _call(self, fn, args, bias_ptr, relu, wkey, bgather=None, src=(0, 0), check=False):
        """Returns True if check is set and the result holds inf / NaN."""
        with self.lock:
            if src != (0, 0):
                self.lib.rk_set_input_types(self.ctx, *src)
            if check:
                self.lib.rk_set_check_finite(self.ctx, 1)
            if bgather is not None:
                self._bg = (ctypes.c_int * 11)(*bgather)
                self.lib.rk_set_bgather(self.ctx, self._bg)
            if bias_ptr or relu:
                self.lib.rk_set_epilogue(self.ctx, bias_ptr or None, 1 if relu else 0)
            if wkey:
                self.lib.rk_set_wcache_key(self.ctx, wkey)
            t0 = time.perf_counter()
            try:
                r = fn(self.ctx, *args)
            finally:
                if src != (0, 0):
                    self.lib.rk_set_input_types(self.ctx, 0, 0)
                if check:
                    self.lib.rk_set_check_finite(self.ctx, 0)
                if bgather is not None:
                    self.lib.rk_set_bgather(self.ctx, None)
                if bias_ptr or relu:
                    self.lib.rk_set_epilogue(self.ctx, None, 0)
                if wkey:
                    self.lib.rk_set_wcache_key(self.ctx, 0)
            if r == _ERR_NONFINITE and check:
                raise NonFiniteInput()
            if r == _ERR_UNSUPPORTED:
                raise UnsupportedShape(f"rknpu {fn.__name__[3:]}: " + self.lib.rk_last_error(self.ctx).decode())
            if r != 0:
                raise RuntimeError(f"rknpu {fn.__name__[3:]} failed: " + self.lib.rk_last_error(self.ctx).decode())
            out_bad = False
            if check:
                st = RkStats()
                self.lib.rk_get_stats(self.ctx, ctypes.byref(st))
                out_bad = bool(st.out_nonfinite)
            _throttle(time.perf_counter() - t0)
            return out_bad

    def gemm(self, batch, M, N, K, a_ptr, sa_b, sa_m, sa_k, b_ptr, sb_b, sb_k, sb_n, c_ptr, sc_b, ldc,
             accumulate=False, precision="fp16", bias_ptr=0, relu=False, wkey=0, bgather=None,
             src=(SRC_F32, SRC_F32), check_finite=False):
        """C = A @ B (+ bias[n]) (ReLU); wkey != 0 caches B's packed form under that key. bgather =
        (C,H,W,kh,kw,sy,sx,pt,pl,oh,ow): b_ptr is a fp32 NCHW tensor x (sb_b = C*H*W) and B[b] is the im2col of
        image b, (K = oh*ow) x (N = C*kh*kw), gathered while packing (fp16 / bf16).
        src = element types (SRC_*) of a and b; strides are in elements. bias and c are always fp32.
        check_finite: raise NonFiniteInput for an inf / NaN operand and return True for a non-finite result
        (both found while packing / unpacking)."""
        return self._call(self.lib.rk_gemm_batched, (PRECISIONS[precision], batch, M, N, K, a_ptr, sa_b, sa_m, sa_k,
                                              b_ptr, sb_b, sb_k, sb_n, c_ptr, sc_b, ldc, 1 if accumulate else 0),
                   bias_ptr, relu, wkey, bgather, tuple(src), check_finite)

    def conv2d(self, N, C, H, W, x_ptr, O, kh, kw, w_ptr, sy, sx, pt, pl, oh, ow, y_ptr,
               accumulate=False, precision="fp16", groups=1, bias_ptr=0, relu=False, wkey=0,
               src=(SRC_F32, SRC_F32), check_finite=False):
        """NCHW convolution; src / check_finite as for gemm()."""
        code = PRECISIONS["bf16" if precision == "bf16" else "fp16"]
        return self._call(self.lib.rk_conv2d_grouped, (code, N, C, H, W, x_ptr, O, kh, kw, w_ptr, sy, sx, pt, pl, oh,
                                                       ow, y_ptr, 1 if accumulate else 0, groups),
                          bias_ptr, relu, wkey, None, tuple(src), check_finite)

    def wcache_drop(self, key):
        with self.lock:
            self.lib.rk_wcache_drop(self.ctx, key)

    def wcache_clear(self):
        with self.lock:
            self.lib.rk_wcache_clear(self.ctx)

    def wcache_info(self):
        return {"bytes": int(self.lib.rk_wcache_bytes(self.ctx)), "entries": int(self.lib.rk_wcache_entries(self.ctx))}

    def set_wcache_mb(self, mb):
        from . import wcache
        wcache.CAP_MB = int(mb)
        with self.lock:
            self.lib.rk_set_wcache_mb(self.ctx, int(mb))

    # backwards compatible single-GEMM entry point
    def gemm_ptr(self, M, N, K, a_ptr, sa_m, sa_k, b_ptr, sb_k, sb_n, c_ptr, ldc, accumulate=False,
                 precision="fp16"):
        self.gemm(1, M, N, K, a_ptr, 0, sa_m, sa_k, b_ptr, 0, sb_k, sb_n, c_ptr, 0, ldc, accumulate, precision)

    def stats(self):
        s = RkStats()
        self.lib.rk_get_stats(self.ctx, ctypes.byref(s))
        return s.as_dict()

    def info(self):
        s = RkInfo()
        self.lib.rk_query(self.ctx, ctypes.byref(s))
        return {"driver_version": s.driver_version, "hw_version": s.hw_version, "iommu": s.iommu,
                "freq_hz": s.freq_hz}

    def set_max_buf_mb(self, mb):
        self.lib.rk_set_max_buf_mb(self.ctx, int(mb))

    def release(self):
        with self.lock:
            self.lib.rk_release(self.ctx)

    def buffer_bytes(self):
        return int(self.lib.rk_buffer_bytes(self.ctx))


_default = None
_default_error = None
_default_lock = threading.Lock()


def _after_fork_in_child():
    """A forked child (a DataLoader worker, multiprocessing) can't use the parent's handle: the thread pool's
    threads don't exist in the child, so the first parallel kernel would wait for them forever, and the NPU
    buffers are shared memory, so using them would corrupt the parent's. Abandon every inherited handle
    (without rk_close, which would try to join those threads); the child opens its own when it needs one."""
    global _default, _default_error, _default_lock
    for npu in list(_instances):
        npu.ctx = None
        npu.lock = threading.Lock()
    _default, _default_error, _default_lock = None, None, threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def default_npu():
    """The shared NPU handle (raises if the NPU is unavailable)."""
    global _default, _default_error
    with _default_lock:
        if _default is None:
            if _default_error is not None:
                raise _default_error
            try:
                _default = NPU()
            except OSError as e:
                _default_error = e
                raise
        return _default


def npu_available():
    """True if the NPU can be opened (never raises)."""
    try:
        default_npu()
        return True
    except OSError:
        return False


def npu_error():
    """Why the NPU is unavailable, or None."""
    npu_available()
    return _default_error
