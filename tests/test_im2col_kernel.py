"""Threaded im2col / col2im (rk3588_torch/im2col.py) against F.unfold + transpose and its autograd, and the
convolution paths that use it (unfold + GEMM fallback, weight gradient) under npu_mode()."""
import itertools
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import rk3588_torch as rt  # noqa: E402
from rk3588_torch import im2col, ops  # noqa: E402

if not rt.npu_available():
    print("SKIP: no NPU")
    sys.exit(0)

torch.manual_seed(0)
im2col.MIN_ELEMS = 1
ops.MIN_MACS = 0            # route even these small convolutions
failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    if not ok or "-v" in sys.argv:
        print(f"{'PASS' if ok else 'FAIL'}  {name} {detail}", flush=True)


def rel(a, b):
    return ((a.double() - b.double()).norm() / (b.double().norm() + 1e-6)).item()


geoms = list(itertools.product(
    [(1, 3, 9, 9), (2, 5, 17, 13), (2, 16, 7, 30), (3, 8, 4, 4), (1, 1, 1, 1)],   # N, C, H, W
    [(1, 1), (3, 3), (3, 1), (5, 3), (2, 4)],                                      # kernel
    [(1, 1), (2, 2), (1, 3)],                                                      # stride
    [(0, 0), (1, 1), (2, 1)],                                                      # padding
    [(1, 1), (2, 2), (1, 2)]))                                                     # dilation
n = bad = 0
for shape, (kh, kw), st, pd, dl in geoms:
    N, C, H, W = shape
    if H + 2 * pd[0] - dl[0] * (kh - 1) - 1 < 0 or W + 2 * pd[1] - dl[1] * (kw - 1) - 1 < 0:
        continue
    x = torch.randn(shape, requires_grad=True)
    ref = F.unfold(x, (kh, kw), dilation=dl, padding=pd, stride=st)                  # N, CK, L
    ref_nlc = ref.transpose(1, 2).reshape(-1, C * kh * kw)
    got = im2col.nlc(x, kh, kw, dl, pd, st)
    n += 1
    if got is None or got.shape != ref_nlc.shape or not torch.equal(got.detach(), ref_nlc.detach()):
        bad += 1
        check(f"im2col {shape} k{kh}x{kw} s{st} p{pd} d{dl}", False)
        continue
    cot = torch.randn_like(ref_nlc)
    got.backward(cot)
    gx_got = x.grad.clone()
    x.grad = None
    ref_nlc.backward(cot)
    if rel(gx_got, x.grad) > 1e-6:
        bad += 1
        check(f"col2im {shape} k{kh}x{kw} s{st} p{pd} d{dl}", False, f"{rel(gx_got, x.grad):.1e}")
check(f"im2col / col2im on {n} geometries", bad == 0, f"{bad} bad")

check("non-fp32 declined", im2col.nlc(torch.randn(1, 3, 8, 8).bfloat16(), 3, 3) is None)
im2col.MIN_ELEMS = 1 << 30
check("small input declined", im2col.nlc(torch.randn(1, 3, 8, 8), 3, 3) is None)
im2col.MIN_ELEMS = 1

# convolutions through the unfold + GEMM fallback (feature maps under 5 rows), forward + both gradients
calls = []
orig = im2col._lib


class Spy:
    def __getattr__(self, name):
        f = getattr(orig(), name)
        return (lambda *a, **kw: (calls.append(a[0]), f(*a, **kw))[1]) if name == "im2col" else f


im2col._lib = Spy
for N, C, O, H, W, k, p, s, native in ((2, 64, 64, 4, 4, 3, 1, 1, False), (4, 32, 48, 3, 12, 3, 1, 1, False),
                                       (2, 16, 32, 3, 3, 3, 1, 1, False), (2, 16, 32, 16, 16, 3, 1, 1, True),
                                       (2, 16, 32, 20, 12, 5, 2, 2, True)):
    x = torch.randn(N, C, H, W, requires_grad=True)
    w = torch.randn(O, C, k, k, requires_grad=True)
    ref_args = [t.detach().double().requires_grad_() for t in (x, w)]
    ref = F.conv2d(*ref_args, padding=p, stride=s)
    cot = torch.randn_like(ref) / ref.numel() ** 0.5
    ref.backward(cot)
    calls.clear()
    with rt.npu_mode():
        y = F.conv2d(x, w, padding=p, stride=s)
        y.backward(cot.float())
    tag = f"conv {N}x{C}x{H}x{W} -> {O} k{k} p{p} s{s}"
    check(tag + " output", rel(y.detach(), ref.detach()) < 5e-3, f"{rel(y.detach(), ref.detach()):.1e}")
    check(tag + " dx", rel(x.grad, ref_args[0].grad) < 5e-3, f"{rel(x.grad, ref_args[0].grad):.1e}")
    check(tag + " dw", rel(w.grad, ref_args[1].grad) < 5e-3, f"{rel(w.grad, ref_args[1].grad):.1e}")
    # fallback convs: im2col forward + col2im in backward; native convs: im2col only in the weight gradient
    check(tag + " used the kernel", (0 in calls) and ((1 in calls) != native), f"calls {calls}")
im2col._lib = orig

print("ALL PASS" if not failures else f"FAILURES: {failures}")
sys.exit(1 if failures else 0)
