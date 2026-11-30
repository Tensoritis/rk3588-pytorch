"""CPU flash attention kernel vs PyTorch's SDPA, forward and forward+backward.
    python3 bench/bench_attn_cpu.py [--threads 1]"""
import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import rk3588_torch as rt  # noqa: E402
from rk3588_torch import attn  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--threads", type=int, default=3)
args = ap.parse_args()
torch.set_num_threads(args.threads)
attn.MIN_WORK = 1
SHAPES = [("gpt 8x8x256x32 causal", (8, 8), 256, 32, True), ("vit 8x4x65x64", (8, 4), 65, 64, False),
          ("llama 4x8x512x64 causal", (4, 8), 512, 64, True), ("small-head 16x12x128x64", (16, 12), 128, 64, False),
          ("long 2x8x1024x64 causal", (2, 8), 1024, 64, True), ("swin win 64x6x49x32", (64, 6), 49, 32, False)]


def t(fn, reps=3):
    fn()
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best * 1e3


print(f"{'shape':28s} {'torch fwd':>10s} {'ours fwd':>10s} {'torch f+b':>10s} {'ours f+b':>10s} {'speedup f+b':>12s}")
for name, lead, L, E, causal in SHAPES:
    q, k, v = (torch.randn(*lead, L, E, requires_grad=True) for _ in range(3))

    def ref():
        F.scaled_dot_product_attention(q, k, v, is_causal=causal)

    def ref_fb():
        F.scaled_dot_product_attention(q, k, v, is_causal=causal).sum().backward()

    def ours():
        attn.sdpa(q, k, v, is_causal=causal)

    def ours_fb():
        attn.sdpa(q, k, v, is_causal=causal).sum().backward()
    a, b, c, d = t(ref), t(ours), t(ref_fb), t(ours_fb)
    print(f"{name:28s} {a:8.1f}ms {b:8.1f}ms {c:8.1f}ms {d:8.1f}ms {c / d:10.2f}x", flush=True)
