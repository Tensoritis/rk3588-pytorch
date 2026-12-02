"""Micro-benchmarks of the NEON tensor-op kernels (rk3588_torch/tensorops.py) against PyTorch's own ops.

    OMP_NUM_THREADS=3 python3 bench/bench_tensorops.py
"""
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rk3588_torch import tensorops  # noqa: E402

torch.set_num_threads(3)
tensorops.MIN_SUM = tensorops.MIN_POOL = tensorops.MIN_FLIP = 0


def med(fn, reps=15):
    fn()
    v = []
    for _ in range(reps):
        s = time.perf_counter()
        fn()
        v.append((time.perf_counter() - s) * 1e3)
    return statistics.median(v)


def row(name, ref, ours):
    a, b = med(ref), med(ours)
    print(f"{name:<46} PyTorch {a:8.2f} ms   NEON {b:8.2f} ms   {a / b:5.1f}x")


for M, N in ((1024, 2048), (1024, 1536), (1024, 512), (8192, 1024), (256, 4096)):
    x = torch.randn(M, N)
    row(f"sum(0) of ({M}, {N})", lambda: x.sum(0), lambda: tensorops.sum_rows(x))
for shape in ((8, 64, 32, 32), (2, 64, 64, 64), (8, 256, 8, 8)):
    x = torch.randn(*shape)
    row(f"sum((0,2,3)) of {shape}", lambda: x.sum((0, 2, 3)), lambda: tensorops.sum_nchw(x))
for shape, cfg in (((8, 64, 64, 64), dict(kernel_size=3, stride=2, padding=1)),
                   ((8, 64, 112, 112), dict(kernel_size=3, stride=2, padding=1)),
                   ((8, 128, 32, 32), dict(kernel_size=2, stride=2)),
                   ((4, 64, 56, 56), dict(kernel_size=3, stride=1, padding=1))):
    x = torch.randn(*shape, requires_grad=True)
    g = torch.randn_like(F.max_pool2d(x, **cfg))

    def ref_fb():
        x.grad = None
        F.max_pool2d(x, **cfg).backward(g)

    def our_fb():
        x.grad = None
        tensorops.max_pool2d(x, **cfg).backward(g)
    row(f"max_pool2d fwd {shape} {cfg['kernel_size']}/{cfg.get('stride')}", lambda: F.max_pool2d(x, **cfg),
        lambda: tensorops.max_pool2d(x, **cfg))
    row(f"max_pool2d fwd+bwd {shape}", ref_fb, our_fb)
for G, O, Cg in ((1, 256, 256), (1, 512, 512), (2, 128, 64), (1, 64, 64)):
    w = torch.randn(O, Cg, 3, 3)
    Og = O // G
    row(f"conv backward-data weight {tuple(w.shape)} G={G}",
        lambda: w.reshape(G, Og, Cg, 3, 3).transpose(1, 2).reshape(G * Cg, Og, 3, 3).flip(2, 3).contiguous(),
        lambda: tensorops.flip_weight(w, G))
