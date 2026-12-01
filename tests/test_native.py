"""Native bf16 / fp16 operands, 3-core re-tiling, cached weights with a changing M, and the library's own
non-finite checks. Needs the NPU."""
import itertools
import sys
import warnings

import torch
import torch.nn.functional as F

import rk3588_torch as rt
from rk3588_torch import ops, wcache

if not rt.npu_available():
    print("SKIP: no NPU")
    sys.exit(0)

torch.manual_seed(0)
npu = rt.default_npu()
failures = 0
TOL = {"fp16": 3e-3, "bf16": 2.5e-2, "int8": 6e-2, "fp16x3": 3e-5}
F32, F16, BF16 = torch.float32, torch.float16, torch.bfloat16


def rel(a, b):
    return ((a.double() - b.double()).norm() / (b.double().norm() + 1e-300)).item()


def check(name, ok, detail=""):
    global failures
    failures += not ok
    if not ok or "-v" in sys.argv:
        print(f"{'PASS' if ok else 'FAIL'}  {name} {detail}", flush=True)


def summary(name, n, worst):
    print(f"ok    {name}: {n} cases, worst rel {worst:.1e}", flush=True)


ops.MIN_MACS = 0
ops.VERIFY = "off"          # every wrong result must show up here, not be hidden by the CPU fallback


def npu_gemm(a, b, precision="fp16", bias=None, relu=False, cache=None):
    before = ops.stats()["fallbacks"]
    out = ops.gemm(a, b, precision, bias=bias, relu=relu, cache_b=cache)
    check("no fallback", ops.stats()["fallbacks"] == before, f"{tuple(a.shape)} {tuple(b.shape)} {precision}")
    return out


# ------------------------------------------------------------------ every dtype pair, precision, layout
n, worst = 0, 0.0
shapes = [(1, 640, 768), (3, 97, 33), (32, 1024, 4096), (32, 4096, 1024), (200, 333, 500), (7, 5000, 130),
          (1030, 64, 257), (5, 16, 16)]
for (M, K, N), prec in itertools.product(shapes, ["fp16", "bf16", "int8", "fp16x3"]):
    a0, b0 = torch.randn(M, K), torch.randn(K, N)
    for da, db in itertools.product([F32, F16, BF16], repeat=2):
        if prec in ("int8", "fp16x3") and (da, db) not in ((F32, F32), (BF16, BF16), (F16, F32)):
            continue
        a, b = a0.to(da), b0.to(db)
        ref = a.double() @ b.double()
        for ta, tb in ((False, False), (True, False), (False, True)):
            if (ta or tb) and (M, K, N) not in ((32, 1024, 4096), (200, 333, 500), (3, 97, 33)):
                continue
            aa = a.t().contiguous().t() if ta else a          # column-major view of the same values
            bb = b.t().contiguous().t() if tb else b
            e = rel(npu_gemm(aa, bb, prec), ref)
            n, worst = n + 1, max(worst, e / TOL[prec])
            check(f"gemm {M}x{K}x{N} {prec} {da} {db} T={ta},{tb}", e < TOL[prec], f"rel {e:.2e}")
print(f"ok    native operand types: {n} cases, worst error / tolerance {worst:.2f}", flush=True)

# strided (every-other-column) operands, in each source type
for dt in (F32, F16, BF16):
    A = torch.randn(70, 600).to(dt)[:, ::2]
    B = torch.randn(300, 500).to(dt)[:, ::2]
    e = rel(npu_gemm(A, B), A.double() @ B.double())
    check(f"strided {dt}", e < TOL["fp16"], f"rel {e:.2e}")

# values far outside fp16's range: the optimistic scaling must rescale, in every source type
for dt, mag in ((F32, 1e6), (BF16, 1e6), (F32, 1e-7), (BF16, 1e-7), (F16, 1e4)):
    a, b = (torch.randn(40, 512) * mag).to(dt), (torch.randn(512, 640) * (1.0 if mag != 1e4 else 1.9)).to(dt)
    for x, y in ((a, b), (b.t(), a.t())):
        e = rel(npu_gemm(x, y), x.double() @ y.double())
        check(f"range {dt} {mag:g}", e < TOL["fp16"], f"rel {e:.2e}")

# bias + relu epilogue with a split-friendly shape
a, b, bias = torch.randn(2, 4096).bfloat16(), torch.randn(4096, 4096).bfloat16(), torch.randn(4096)
e = rel(npu_gemm(a, b, bias=bias, relu=True), torch.relu(a.double() @ b.double() + bias))
check("epilogue after re-tiling", e < TOL["fp16"], f"rel {e:.2e}")
print("ok    strided / out-of-range / epilogue")

# batched, including a broadcast batch
a = torch.randn(6, 17, 640).bfloat16()
b = torch.randn(6, 640, 900)
e = rel(npu_gemm(a, b), a.double() @ b.double())
check("batched", e < TOL["fp16"], f"rel {e:.2e}")
e = rel(npu_gemm(a, b[:1].expand(6, -1, -1)), a.double() @ b[:1].double())
check("batched broadcast", e < TOL["fp16"], f"rel {e:.2e}")

# ------------------------------------------------------------------ 3-core re-tiling gives the same answers
for M, K, N in ((32, 4096, 4096), (13, 2048, 1000), (128, 1024, 4096), (64, 1024, 1024), (1, 4096, 4096),
                (500, 768, 768)):
    a, b = torch.randn(M, K), torch.randn(K, N)
    npu.set_split(False)
    one = npu_gemm(a, b)
    t_off = npu.stats()["tasks"]
    npu.set_split(True)
    three = npu_gemm(a, b)
    t_on = npu.stats()["tasks"]
    e = rel(three, one)
    check(f"re-tiled {M}x{K}x{N}", e < 1e-3 and rel(three, a.double() @ b.double()) < TOL["fp16"],
          f"rel to unsplit {e:.2e}, tasks {t_off} -> {t_on}")
    print(f"ok    re-tiling {M}x{K}x{N}: tasks {t_off} -> {t_on}")

# ------------------------------------------------------------------ cached weights, changing M
for K, N, dt in ((1024, 4096, F32), (768, 3072, BF16), (4096, 1024, F16), (512, 100, F32), (2048, 2048, BF16),
                 (1536, 8960, BF16)):
    wcache.clear()
    w = torch.randn(K, N).to(dt)
    for _ in range(3):
        npu_gemm(torch.randn(64, K), w, cache="t.w")
    worst, hits, total = 0.0, 0, 0
    for M in (64, 1, 2, 5, 17, 32, 63, 129, 300, 1021, 3000, 1, 64):
        a = torch.randn(M, K)
        out = npu_gemm(a, w, cache="t.w")
        total += 1
        hits += npu.stats()["cache_hits"] > 0
        e = rel(out, a.double() @ w.double())
        worst = max(worst, e)
        check(f"cached {K}x{N} M={M}", e < TOL["fp16"], f"rel {e:.2e}")
    print(f"ok    cached weight {K}x{N} {dt}: {hits}/{total} calls reused the packed copy, worst rel {worst:.1e}")
    check(f"cache reuse across M ({K}x{N})", hits >= total - 3, f"{hits}/{total}")
wcache.clear()

# ------------------------------------------------------------------ convolutions in every dtype, with re-tiling
n, worst = 0, 0.0
convs = [(1, 64, 56, 56, 64, 3, 1, 1), (1, 3, 224, 224, 64, 7, 2, 3), (1, 256, 14, 14, 256, 1, 1, 0),
         (4, 32, 32, 32, 48, 3, 1, 1), (1, 100, 40, 41, 50, 5, 1, 2), (2, 64, 64, 64, 32, 2, 2, 0),
         (1, 512, 7, 7, 512, 3, 1, 1), (1, 40, 30, 200, 24, 3, 1, 0)]
for (N_, C, H, W, O, k, s, p) in convs:
    x0, w0, bias = torch.randn(N_, C, H, W), torch.randn(O, C, k, k) / (C * k * k) ** 0.5, torch.randn(O)
    for dx, dw in itertools.product([F32, BF16, F16], repeat=2):
        x, w = x0.to(dx), w0.to(dw)
        ref = F.conv2d(x.double(), w.double(), bias.double(), s, p)
        for prec in ("fp16", "bf16"):
            before = ops.stats()["fallbacks"]
            got = ops.conv(x, w, s, p, prec, 1, bias)
            check("conv no fallback", ops.stats()["fallbacks"] == before)
            e = rel(got, ref)
            n, worst = n + 1, max(worst, e / TOL[prec])
            check(f"conv {N_}x{C}x{H}x{W}->{O} k{k} {prec} {dx} {dw}", e < TOL[prec], f"rel {e:.2e}")
print(f"ok    native convolutions: {n} cases, worst error / tolerance {worst:.2f}", flush=True)
for kh, kw in ((1, 1), (1, 3), (3, 1), (2, 2), (1, 4), (3, 3), (1, 7), (5, 5), (7, 1), (11, 11)):
    x, w = torch.randn(2, 70, 40, 44), torch.randn(40, 70, kh, kw) * 0.05
    for src in (w, w.bfloat16()):
        got = ops.conv(x, src, 1, 0, "fp16")
        e = rel(got, F.conv2d(x.double(), src.double()))
        check(f"conv weight scatter {kh}x{kw}", e < TOL["fp16"], f"rel {e:.2e}")
x, w = torch.randn(3, 128, 40, 40).bfloat16(), torch.randn(128, 4, 3, 3).bfloat16() * 0.1
e = rel(ops.conv(x, w, 1, 1, "fp16", 32), F.conv2d(x.double(), w.double(), padding=1, groups=32))
check("grouped bf16 conv", e < TOL["fp16"], f"rel {e:.2e}")
print("ok    conv weight scatter (every kernel size) and grouped")

# images too wide for the convolution buffer are cut into vertical halves (the ResNet stem, large inputs)
for (N_, C, H, W, O, k, s, p) in ((1, 3, 224, 224, 64, 7, 2, 3), (2, 3, 320, 320, 64, 7, 2, 3), (1, 3, 512, 640, 32, 3, 1, 1),
                                  (1, 64, 100, 1200, 64, 3, 1, 1), (2, 3, 224, 225, 96, 11, 4, 2),
                                  (1, 128, 64, 800, 64, 5, 2, 2), (1, 32, 37, 2000, 32, 3, 3, 1)):
    for dt in (F32, BF16):
        x, w, bias = torch.randn(N_, C, H, W).to(dt), (torch.randn(O, C, k, k) / (C * k * k) ** 0.5).to(dt), torch.randn(O)
        ref = torch.relu(F.conv2d(x.double(), w.double(), bias.double(), s, p))
        before = ops.stats()["fallbacks"]
        got = ops.conv(x, w, s, p, "fp16", 1, bias, True)
        e = rel(got, ref)
        check(f"wide conv {C}x{H}x{W} k{k} s{s} {dt}", e < TOL["fp16"] and ops.stats()["fallbacks"] == before, f"rel {e:.2e}")
        print(f"ok    wide conv {N_}x{C}x{H}x{W} k{k} s{s} {dt}: rel {e:.1e}, NPU {npu.stats()['tasks']} tasks")
check("NPU still enabled after wide convolutions", ops.is_enabled())

# large kernels / many channels with weights too big for the buffer: these shapes used to hang the NPU
for (N_, C, H, W, O, k) in ((1, 64, 20, 20, 48, 11), (2, 70, 40, 44, 40, 11), (1, 64, 40, 40, 64, 9), (1, 128, 20, 20, 64, 11),
                            (1, 256, 28, 28, 256, 3), (1, 256, 14, 14, 64, 7), (1, 512, 14, 14, 128, 5), (1, 96, 56, 56, 128, 7),
                            (1, 32, 30, 30, 64, 11), (1, 512, 28, 28, 512, 3), (1, 128, 112, 112, 128, 3),
                            (1, 256, 56, 56, 256, 3), (1, 64, 224, 224, 64, 3), (1, 32, 48, 48, 32, 13), (1, 192, 13, 13, 384, 3),
                            (1, 96, 27, 27, 256, 5)):
    x, w = torch.randn(N_, C, H, W), torch.randn(O, C, k, k) / (C * k * k) ** 0.5
    before = ops.stats()["fallbacks"]
    got = ops.conv(x, w, 1, k // 2, "fp16")
    e = rel(got, F.conv2d(x, w, padding=k // 2))
    check(f"conv {C}x{H}x{W}->{O} k{k}", e < TOL["fp16"] and ops.stats()["fallbacks"] == before, f"rel {e:.2e}")
    print(f"ok    conv {C}x{H}x{W}->{O} k{k}: rel {e:.1e}, NPU {npu.stats()['tasks']} tasks")
    if not ops.is_enabled():
        break
check("NPU still enabled after large convolutions", ops.is_enabled())

# ------------------------------------------------------------------ non-finite values are never lost
bad_values = (float("inf"), float("-inf"), float("nan"))
n = 0
for prec in ("fp16", "bf16", "int8", "fp16x3"):
    for dt in (F32, BF16, F16):
        for M, K, N in ((1, 640, 768), (50, 333, 517), (300, 512, 512)):
            for which, v in itertools.product(("a", "b"), bad_values):
                a, b = torch.randn(M, K).to(dt), torch.randn(K, N).to(dt)
                t = a if which == "a" else b
                t.view(-1)[(t.numel() * 2) // 3] = v
                got = ops.gemm(a, b, prec)
                ref = a.float() @ b.float()
                same = torch.equal(torch.isnan(got), torch.isnan(ref)) and \
                    torch.equal(torch.isinf(got), torch.isinf(ref))
                n += 1
                check(f"non-finite {which}={v} {prec} {dt} {M}x{K}x{N}", same)
# a NaN in the last element, a transposed operand, a cached weight, and the epilogue
a, b = torch.randn(33, 500), torch.randn(500, 70)
a[-1, -1] = float("nan")
check("nan in last element", torch.isnan(ops.gemm(a, b)[-1]).all())
check("nan, transposed", torch.isnan(ops.gemm(a.t().contiguous().t(), b)[-1]).all())
wcache.clear()
w = torch.randn(500, 600)
w[-1, -1] = float("inf")
for _ in range(4):
    got = ops.gemm(torch.randn(64, 500), w, cache_b="t.nf")
    check("inf in cached weight", not torch.isfinite(got[:, -1]).any() and torch.isfinite(got[:, :-1]).all())
check("non-finite weight not cached", wcache.info()["entries"] == 0)
for dx, v in itertools.product((F32, BF16), bad_values):
    x, w = torch.randn(2, 64, 40, 40).to(dx), torch.randn(64, 64, 3, 3)
    x[1, 63, 39, 39] = v
    got = ops.conv(x, w, 1, 1)
    ref = F.conv2d(x.float(), w, padding=1)
    check(f"conv non-finite x={v} {dx}", torch.equal(torch.isfinite(got), torch.isfinite(ref)))
    x[1, 63, 39, 39] = 0
    w[63, 5, 2, 2] = v
    got = ops.conv(x, w, 1, 1)
    check(f"conv non-finite w={v} {dx}", torch.equal(torch.isfinite(got), torch.isfinite(F.conv2d(x.float(), w, padding=1))))
    n += 2
# huge finite values are not mistaken for non-finite ones, and an overflowing result is reported correctly
for dt in (F32, BF16):
    a, b = torch.full((16, 256), 1e20).to(dt), torch.full((256, 64), 1e-20).to(dt)
    got = ops.gemm(a, b)
    check(f"huge finite {dt}", rel(got, a.double() @ b.double()) < TOL["fp16"], f"rel {rel(got, a.double() @ b.double()):.2e}")
a, b = torch.full((16, 256), 1e30), torch.full((256, 64), 1e10)
check("overflowing result is inf, as on the CPU", torch.isinf(ops.gemm(a, b)).all())
print(f"ok    non-finite handling: {n}+ cases")
check("the NPU stayed enabled", ops.is_enabled())

print("ALL PASS" if not failures else f"FAILURES: {failures}")
sys.exit(1 if failures else 0)
