"""NEON tensor-op kernels (rk3588_torch/tensorops.py) vs PyTorch: bias-gradient sums, max_pool2d forward and
backward (values and gradient routing must match ATen exactly, ties and NaNs included), the conv backward-data
weight flip, and routing under npu_mode() through Linear / Conv2d / MaxPool2d.

    python3 tests/test_tensorops.py
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import rk3588_torch as rt  # noqa: E402
from rk3588_torch import tensorops  # noqa: E402

tensorops.MIN_SUM = tensorops.MIN_POOL = tensorops.MIN_FLIP = 0
torch.manual_seed(0)
fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name:<46} {detail}")


def rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()


# ---- sums ------------------------------------------------------------------------------------------------
for M, N in ((1024, 2048), (1024, 1536), (4096, 512), (300, 70), (257, 16), (10000, 33), (20000, 130), (5, 64)):
    x = torch.randn(M, N) * 3 + 1
    y = tensorops.sum_rows(x)
    check(f"sum_rows {M}x{N}", y is not None and rel(y, x.double().sum(0)) < 2e-6,
          "" if y is None else f"{rel(y, x.double().sum(0)):.1e}")
for shape in ((8, 64, 32, 32), (2, 3, 200, 201), (4, 130, 7, 9), (1, 17, 3, 3), (16, 1, 64, 64)):
    x = torch.randn(*shape) * 2 - 0.5
    y = tensorops.sum_nchw(x)
    check(f"sum_nchw {shape}", y is not None and rel(y, x.double().sum((0, 2, 3))) < 2e-6)
check("sum_rows rejects non-contiguous", tensorops.sum_rows(torch.randn(64, 64).t()) is None)
check("sum_rows rejects fp64", tensorops.sum_rows(torch.randn(64, 64, dtype=torch.float64)) is None)

# ---- max_pool2d --------------------------------------------------------------------------------------------
CONFIGS = [
    dict(kernel_size=3, stride=2, padding=1),
    dict(kernel_size=2, stride=2),
    dict(kernel_size=3, stride=1, padding=1),
    dict(kernel_size=3, stride=2, padding=0, ceil_mode=True),
    dict(kernel_size=3, stride=2, padding=1, ceil_mode=True),
    dict(kernel_size=3, stride=1, padding=1, dilation=2),
    dict(kernel_size=3, stride=2, padding=1, dilation=3),
    dict(kernel_size=(2, 3), stride=(1, 2), padding=(1, 1)),
    dict(kernel_size=5, stride=None, padding=2),
    dict(kernel_size=7, stride=3, padding=3),
    dict(kernel_size=(3, 1), stride=(2, 1)),
]
for cfg in CONFIGS:
    for kind in ("randn", "ties", "nan"):
        x = torch.randn(3, 5, 23, 31)
        if kind == "ties":
            x = torch.randint(0, 4, x.shape).float()
        if kind == "nan":
            x.view(-1)[torch.randint(0, x.numel(), (40,))] = float("nan")
        xa, xb = x.clone().requires_grad_(), x.clone().requires_grad_()
        ref = F.max_pool2d(xa, **cfg)
        ours = tensorops.max_pool2d(xb, **cfg)
        if ours is None:
            check(f"max_pool2d {cfg} {kind}", False, "not handled")
            continue
        g = torch.randn_like(ref)
        ref.backward(g)
        ours.backward(g)
        same_f = ref.shape == ours.shape and torch.equal(torch.nan_to_num(ref, nan=-7e9), torch.nan_to_num(ours, nan=-7e9))
        same_b = torch.equal(xa.grad, xb.grad)
        check(f"max_pool2d {str(cfg)[:38]:<38} {kind}", same_f and same_b, f"fwd={same_f} bwd={same_b}")
check("max_pool2d rejects return_indices", tensorops.max_pool2d(torch.randn(1, 1, 8, 8), 2, return_indices=True) is None)
check("max_pool2d rejects channels_last",
      tensorops.max_pool2d(torch.randn(2, 3, 8, 8).contiguous(memory_format=torch.channels_last), 2) is None)

# ---- conv backward-data weight -------------------------------------------------------------------------------
for G, O, Cg, kh, kw in ((1, 256, 256, 3, 3), (2, 64, 16, 3, 3), (4, 32, 8, 5, 3), (1, 8, 3, 7, 7), (8, 16, 1, 3, 3)):
    w = torch.randn(O, Cg, kh, kw)
    Og = O // G
    want = w.reshape(G, Og, Cg, kh, kw).transpose(1, 2).reshape(G * Cg, Og, kh, kw).flip(2, 3).contiguous()
    got = tensorops.flip_weight(w, G)
    check(f"flip_weight G={G} {tuple(w.shape)}", got is not None and torch.equal(got, want))

# ---- through the library -----------------------------------------------------------------------------------------
def grads(enabled, build, x_shape):
    tensorops.ENABLED = enabled
    torch.manual_seed(1)
    model = build()
    x = torch.randn(*x_shape, requires_grad=True)
    with rt.npu_mode():
        out = model(x)
        out.square().mean().backward()
    tensorops.ENABLED = True
    return [p.grad.clone() for p in model.parameters()] + [x.grad.clone()], out.detach()


for name, build, shape in (
        ("Linear bias grad", lambda: nn.Sequential(nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, 128)), (256, 256)),
        ("Conv2d bias grad + dX", lambda: nn.Sequential(nn.Conv2d(8, 32, 3, 1, 1), nn.ReLU(), nn.Conv2d(32, 16, 3, 1, 1)),
         (4, 8, 24, 24)),
        ("grouped Conv2d dX", lambda: nn.Sequential(nn.Conv2d(16, 32, 3, 1, 1, groups=2), nn.ReLU(), nn.Conv2d(32, 32, 3, 2, 1, groups=4)),
         (4, 16, 24, 24)),
        ("conv + max_pool2d", lambda: nn.Sequential(nn.Conv2d(3, 16, 5, 1, 2), nn.ReLU(), nn.MaxPool2d(3, 2, 1),
                                                    nn.Conv2d(16, 16, 3, 1, 1)), (4, 3, 32, 32))):
    g_off, y_off = grads(False, build, shape)
    g_on, y_on = grads(True, build, shape)
    err = max(rel(a, b) for a, b in zip(g_on, g_off))
    check(f"npu_mode {name}", err < 1e-4 and rel(y_on, y_off) < 1e-6, f"max grad rel {err:.1e}")

print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
