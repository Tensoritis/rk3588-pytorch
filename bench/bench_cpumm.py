"""Small-batch matmul: PyTorch's F.linear (bf16 / fp16: upcast to fp32 first, as npu_mode() did) against the NEON
kernel (rk3588_torch/fastmm.py). Median ms per call."""
import time

import torch
import torch.nn.functional as F

from rk3588_torch import fastmm

torch.set_num_threads(4)


def t(fn, n=15):
    for _ in range(3):
        fn()
    ts = []
    for _ in range(n):
        a = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - a) * 1000)
    ts.sort()
    return ts[n // 2]


SHAPES = [(64, 64), (576, 576), (576, 1536), (1536, 576), (2048, 512), (576, 16000), (32, 8192)]
with torch.inference_mode():
    for dt in (torch.float32, torch.bfloat16, torch.float16):
        for M in (1, 2, 4, 8, 16, 32, 64, 128, 256):
            for K, N in SHAPES:
                if M * K * N > 4e8 or (dt == torch.float16 and (M not in (1, 8, 64) or K != 576)):
                    continue
                x, w = torch.randn(M, K).to(dt), torch.randn(N, K).to(dt)
                wt = torch.randn(K, N).to(dt)
                if dt == torch.float32:
                    ref_l, ref_m = (lambda: F.linear(x, w)), (lambda: x @ wt)
                else:
                    ref_l = lambda: F.linear(x.float(), w.float()).to(dt)    # noqa: E731
                    ref_m = lambda: (x.float() @ wt.float()).to(dt)          # noqa: E731
                a, b = t(ref_l), t(lambda: fastmm.run(x, w.t()).to(dt))
                c, d = t(ref_m), t(lambda: fastmm.run(x, wt).to(dt))
                err = ((fastmm.run(x, w.t()).double() - x.double() @ w.double().t()).abs().max()
                       / (x.double() @ w.double().t()).abs().max()).item()
                err2 = ((fastmm.run(x, wt).double() - x.double() @ wt.double()).abs().max()
                        / (x.double() @ wt.double()).abs().max()).item()
                print(f"{str(dt)[6:]:8s} M={M:3d} K={K:5d} N={N:5d} | linear torch {a:8.3f} ours {b:8.3f} "
                      f"({a / b:5.1f}x) | a@b torch {c:8.3f} ours {d:8.3f} ({c / d:5.1f}x) | err {max(err, err2):.1e}",
                      flush=True)
