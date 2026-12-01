"""CPU kernels vs PyTorch's own on this board: optimizer steps, normalizations, softmax family, cross-entropy and
attention (OMP_NUM_THREADS=3). `--only optim|norm|attn` runs one part."""
import statistics
import sys
import time

import torch
import torch.nn.functional as F

import rk3588_torch as rk
from rk3588_torch import norm, ops, optim

torch.set_num_threads(3)
torch.manual_seed(0)
norm.MIN_ELEMS = 1
only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None


def t(fn, reps=7, nap=0.02):
    fn()
    v = []
    for _ in range(reps):
        s = time.perf_counter()
        fn()
        v.append((time.perf_counter() - s) * 1e3)
        time.sleep(nap)
    return statistics.median(v)


if only in (None, "optim"):
    models = {"transformer (200 tensors, 12M)": [(768, 768)] * 20 + [(768,)] * 120 + [(768, 64)] * 60,
              "large linear (4 tensors, 8M)": [(2048, 2048), (2048, 1024), (1024, 2048), (2048,)],
              "LoRA (96 small, 1.2M)": [(768, 16), (16, 768)] * 48}
    for label, shapes in models.items():
        print(f"optimizer step ms - {label}")
        for dtype in (torch.float32, torch.bfloat16):
            for kind, kw in (("SGD", dict(lr=1e-3, momentum=0.9, weight_decay=0.01)), ("Adam", dict(lr=1e-3)),
                             ("AdamW", dict(lr=1e-3))):
                res = []
                for variant in ("torch", "torch fused", "rk3588"):
                    ps = [torch.nn.Parameter(torch.randn(s).to(dtype)) for s in shapes]
                    for p in ps:
                        p.grad = torch.randn(p.shape).to(dtype) * 0.01
                    try:
                        if variant == "rk3588":
                            o = getattr(optim, kind)(ps, **kw)
                        else:
                            o = getattr(torch.optim, kind)(ps, fused=variant.endswith("fused"), **kw)
                        o.step()
                        res.append(t(o.step, 5, 0.05))
                    except Exception as e:                      # noqa: BLE001
                        res.append(float("nan"))
                        print("    ", variant, type(e).__name__, str(e)[:100])
                print(f"  {kind:<5} {str(dtype)[6:]:<8} torch {res[0]:8.1f}   torch fused=True {res[1]:8.1f}   "
                      f"rk3588 {res[2]:7.1f}   speedup {min(res[:2]) / res[2]:5.1f}x", flush=True)


def both(fn, x, *rest):
    a = x.clone().requires_grad_()
    y = fn(a, *rest)
    g = torch.ones_like(y)
    fwd = t(lambda: fn(a, *rest))
    # the backward alone, on one retained graph
    bwd = t(lambda: torch.autograd.grad(y, a, g, retain_graph=True))
    return fwd, bwd


if only in (None, "norm"):
    print("kernel ms (forward / backward): PyTorch vs rk3588")
    cases = []
    for dtype in (torch.float32, torch.bfloat16):
        for shape in ((4, 64), (8, 128), (1, 768), (8, 768), (32, 768), (128, 768), (1024, 768), (4096, 768),
                      (512, 4096)):
            D = shape[-1]
            w, b = torch.ones(D, dtype=dtype), torch.zeros(D, dtype=dtype)
            cases.append((f"layer_norm {shape}", dtype, torch.randn(shape),
                          lambda x, w=w, b=b, D=D: F.layer_norm(x, (D,), w, b),
                          lambda x, w=w, b=b, D=D: norm.layer_norm(x, (D,), w, b)))
        for shape, G in (((1, 32, 8, 8), 8), ((2, 64, 28, 28), 32), ((8, 128, 56, 56), 32), ((4, 320, 64, 64), 32)):
            C = shape[1]
            w, b = torch.ones(C, dtype=dtype), torch.zeros(C, dtype=dtype)
            cases.append((f"group_norm {shape}", dtype, torch.randn(shape),
                          lambda x, w=w, b=b, G=G: F.group_norm(x, G, w, b),
                          lambda x, w=w, b=b, G=G: norm.group_norm(x, G, w, b)))
        for shape in ((4, 64), (16, 128), (32, 128), (8, 1000), (64, 1000), (8, 12, 197, 197), (4, 12, 512, 512),
                      (1, 151936), (128, 32000)):
            cases.append((f"softmax {shape}", dtype, torch.randn(shape),
                          lambda x: torch.softmax(x, -1), lambda x: norm.softmax(x, -1)))
        for shape in ((16, 128), (64, 1000), (128, 32000)):
            cases.append((f"log_softmax {shape}", dtype, torch.randn(shape),
                          lambda x: torch.log_softmax(x, -1), lambda x: norm.log_softmax(x, -1)))
        for rows, V in ((8, 10), (32, 100), (64, 1000), (512, 1000), (128, 32000), (256, 151936 // 4)):
            tgt = torch.randint(V, (rows,))
            cases.append((f"cross_entropy {rows}x{V}", dtype, torch.randn(rows, V),
                          lambda x, g=tgt: F.cross_entropy(x, g), lambda x, g=tgt: norm.cross_entropy(x, g)))
    for name, dtype, x, ref, ours in cases:
        x = x.to(dtype)
        try:
            a, b = both(ref, x), both(ours, x)
        except Exception as e:                                  # noqa: BLE001
            print(f"  {name}: {type(e).__name__} {str(e)[:150]}")
            continue
        print(f"  {name:<34} {str(dtype)[6:]:<8} {x.numel():>9} el   fwd {a[0]:8.3f} / {b[0]:7.3f} ({a[0] / b[0]:5.1f}x)"
              f"   bwd {a[1]:8.3f} / {b[1]:7.3f} ({a[1] / max(b[1], 1e-3):5.1f}x)", flush=True)

if only in (None, "attn"):
    norm.MIN_ELEMS = None
    print("attention ms, forward and forward+backward (B, heads, L, S, head dim): PyTorch CPU vs this library")
    ops.VERIFY = "off"
    ops.MIN_MACS = 0
    for dtype in (torch.float32, torch.bfloat16):
        for B, H, L, S, E, causal in ((1, 12, 64, 64, 64, True), (4, 12, 128, 128, 64, True),
                                      (1, 12, 512, 512, 64, True), (4, 12, 512, 512, 64, False),
                                      (1, 9, 1, 1024, 128, False), (8, 12, 197, 197, 64, False),
                                      (2, 16, 1024, 1024, 64, True)):
            q = torch.randn(B, H, L, E).to(dtype).requires_grad_()
            k = torch.randn(B, H, S, E).to(dtype).requires_grad_()
            v = torch.randn(B, H, S, E).to(dtype).requires_grad_()

            def ref():
                return F.scaled_dot_product_attention(q, k, v, is_causal=causal)

            def ours():
                return ops.scaled_dot_product_attention(q, k, v, is_causal=causal)

            def bwd(f):
                y = f()
                torch.autograd.grad(y, (q, k, v), torch.ones_like(y))

            r = (t(ref, 3), t(lambda: bwd(ref), 3))
            o = (t(ours, 3), t(lambda: bwd(ours), 3))
            norm.ENABLED = False                # the same NPU path with the attention softmax in PyTorch ops
            u = (t(ours, 3), t(lambda: bwd(ours), 3))
            norm.ENABLED = True
            auto = ops.attention_on_npu(L, S, E)
            print(f"  {B}x{H}x{L}x{S}x{E} causal={causal!s:<5} {str(dtype)[6:]:<8} fwd {r[0]:8.1f} / {o[0]:7.1f} "
                  f"({r[0] / o[0]:4.1f}x)   fwd+bwd {r[1]:8.1f} / {o[1]:7.1f} ({r[1] / o[1]:4.1f}x)   "
                  f"without the fused softmax {u[0]:7.1f} / {u[1]:7.1f}   npu_mode would use NPU: {auto}", flush=True)
