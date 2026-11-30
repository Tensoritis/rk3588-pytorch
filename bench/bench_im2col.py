"""Threaded im2col (+ col2im backward) vs F.unfold -> transpose -> reshape (+ its fold backward), same thread count.
    python3 bench/bench_im2col.py [--threads 3]"""
import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import rk3588_torch as rt  # noqa: E402
from rk3588_torch import im2col  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--threads", type=int, default=3)
args = ap.parse_args()
torch.set_num_threads(args.threads)
im2col.MIN_ELEMS = 1
GEOMS = [("unet 4x64x64x64 k3 p1", (4, 64, 64, 64), 3, 1, 1), ("resnet 8x64x28x28 k3 p1", (8, 64, 28, 28), 3, 1, 1),
         ("small map 16x256x4x4 k3 p1", (16, 256, 4, 4), 3, 1, 1), ("stem 8x3x64x64 k7 s2 p3", (8, 3, 64, 64), 7, 2, 3),
         ("tcn 8x128x1x512 k1x3 p0x1", (8, 128, 1, 512), (1, 3), 1, (0, 1))]


def t(fn, reps=5):
    fn()
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best * 1e3


print(f"{'geometry':30s} {'torch fwd':>10s} {'ours fwd':>10s} {'torch f+b':>10s} {'ours f+b':>10s} {'speedup f+b':>12s}")
for name, shape, k, s, p in GEOMS:
    kh, kw = (k, k) if isinstance(k, int) else k
    pd = (p, p) if isinstance(p, int) else p
    st = (s, s)
    x = torch.randn(shape, requires_grad=True)
    C = shape[1]

    def ref():
        return F.unfold(x, (kh, kw), padding=pd, stride=st).transpose(1, 2).reshape(-1, C * kh * kw)

    def ours():
        return im2col.nlc(x, kh, kw, (1, 1), pd, st)
    g = torch.randn_like(ref())
    a, b = t(ref), t(ours)
    c = t(lambda: ref().backward(g))
    d = t(lambda: ours().backward(g))
    print(f"{name:30s} {a:8.1f}ms {b:8.1f}ms {c:8.1f}ms {d:8.1f}ms {c / d:10.2f}x", flush=True)
