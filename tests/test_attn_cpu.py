"""CPU flash attention kernel (rk3588_torch/attn.py) against PyTorch SDPA computed in fp64: output and the gradients
of q, k, v for causal / non-causal, bool and float masks, GQA, odd lengths, bf16, plus routing under npu_mode()."""
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import rk3588_torch as rt  # noqa: E402
from rk3588_torch import attn  # noqa: E402

if not rt.npu_available():
    print("SKIP: no NPU")
    sys.exit(0)

torch.manual_seed(0)
attn.MIN_WORK = 1
failures = 0


def rel(a, b):
    """relative error with an absolute floor (a gradient that is exactly zero has no meaningful relative error)"""
    return ((a.double() - b.double()).norm() / (b.double().norm() + 1e-6)).item()


def check(name, ok, detail=""):
    global failures
    failures += not ok
    if not ok or "-v" in sys.argv:
        print(f"{'PASS' if ok else 'FAIL'}  {name} {detail}", flush=True)


def case(name, lead, L, S, E, Ev=None, causal=False, mask=None, gqa=None, dtype=torch.float32, scale=None,
         zero_grad=False):
    Ev = Ev or E
    hq = lead[-1] if gqa else None
    qs = (*lead, L, E)
    ks = (*lead[:-1], gqa, S, E) if gqa else (*lead, S, E)
    vs = (*lead[:-1], gqa, S, Ev) if gqa else (*lead, S, Ev)
    q, k, v = (torch.randn(s, dtype=dtype) for s in (qs, ks, vs))
    a = [t.clone().requires_grad_() for t in (q, k, v)]
    b = [t.double().requires_grad_() for t in (q, k, v)]
    kw = dict(is_causal=causal, scale=scale)
    if gqa:
        kw["enable_gqa"] = True
    mk = {}
    if mask is not None:
        mk["attn_mask"] = mask
    y = attn.sdpa(*a, **kw, **mk)
    if y is None:
        check(name + ": kernel declined", False)
        return
    mref = mask.double() if mask is not None and mask.dtype != torch.bool else mask
    yb = F.scaled_dot_product_attention(*b, is_causal=causal, scale=scale, **({"enable_gqa": True} if gqa else {}),
                                        **({"attn_mask": mref} if mask is not None else {}))
    cot = torch.randn_like(yb) / max(1, yb.numel()) ** 0.5
    y.backward(cot.to(y.dtype))
    yb.backward(cot)
    tol = 3e-6 if dtype == torch.float32 else 8e-3
    tol_g = 3e-5 if dtype == torch.float32 else 2e-2
    e0 = rel(y.detach(), yb.detach())
    check(name + " output", y.dtype == dtype and y.shape == yb.shape and e0 < tol, f"{e0:.1e}")
    if zero_grad:                                         # q / k gradients are exactly zero: only noise is left
        small = max(x.grad.abs().max().item() for x in a[:2])
        check(name + " grads ~0", small < 1e-6, f"{small:.1e}")
        return
    errs = [rel(x.grad, z.grad) for x, z in zip(a, b)]
    check(name + " grads", max(errs) < tol_g, " ".join(f"{e:.1e}" for e in errs))


for E, Ev in ((32, 32), (64, 64), (80, 80), (128, 128), (64, 32), (16, 48)):
    case(f"E{E} Ev{Ev}", (2, 4), 70, 70, E, Ev)
    case(f"E{E} Ev{Ev} causal", (2, 4), 70, 70, E, Ev, causal=True)
case("odd lengths", (3,), 37, 101, 64)
case("odd lengths causal", (3,), 37, 101, 64, causal=True)
case("L>S causal", (2,), 100, 30, 64, causal=True)
case("S>L causal", (2,), 30, 100, 64, causal=True)
case("tiny (softmax of one key)", (1,), 1, 1, 8, zero_grad=True)
case("one query row", (4,), 1, 200, 64)
case("explicit scale", (2, 2), 64, 64, 64, scale=0.1)
case("long", (1, 2), 300, 300, 64, causal=True)
B, H, L, S = 2, 4, 50, 70
pad = torch.ones(B, 1, 1, S, dtype=torch.bool)
pad[0, :, :, 50:] = False
pad[1, :, :, 60:] = False
case("bool padding mask (B,1,1,S)", (B, H), L, S, 64, mask=pad)
case("bool mask (L,S)", (B, H), L, S, 64, mask=torch.rand(L, S) > 0.2)
case("float mask (B,H,L,S)", (B, H), L, S, 64, mask=torch.randn(B, H, L, S))
case("float mask (H,L,S) broadcast over B", (B, H), L, S, 64, mask=torch.randn(1, H, L, S))
case("float mask (L,S)", (B, H), L, S, 64, mask=torch.randn(L, S))
case("GQA 8:2", (2, 8), 40, 40, 64, causal=True, gqa=2)
case("bf16", (2, 4), 64, 64, 64, dtype=torch.bfloat16, causal=True)

# declines (PyTorch handles these)
q = torch.randn(2, 4, 16, 64)
check("dropout declined", attn.sdpa(q, q, q, dropout_p=0.1) is None)
check("E % 4 declined", attn.sdpa(*(torch.randn(2, 16, 62),) * 3) is None)
check("mask needing grad declined", attn.sdpa(q, q, q, attn_mask=torch.randn(16, 16, requires_grad=True)) is None)
check("mask + is_causal declined", attn.sdpa(q, q, q, attn_mask=torch.ones(16, 16, dtype=torch.bool), is_causal=True) is None)
attn.MIN_WORK = 1 << 40
check("small problem declined", attn.sdpa(q, q, q) is None)
attn.MIN_WORK = 1

# routing: F.scaled_dot_product_attention and nn.MultiheadAttention under npu_mode()
q, k, v = (torch.randn(2, 4, 64, 64, requires_grad=True) for _ in range(3))
ref = F.scaled_dot_product_attention(*(t.double() for t in (q, k, v)), is_causal=True)
calls = []
real = attn._Attn.forward
orig_lib = attn._lib


class Spy:
    def __getattr__(self, n):
        f = getattr(orig_lib(), n)
        return (lambda *a, **kw: (calls.append(n), f(*a, **kw))[1]) if n == "attention" else f


attn._lib = Spy
with rt.npu_mode():
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    y.sum().backward()
check("npu_mode routes SDPA to the CPU kernel", len(calls) == 2, f"{len(calls)} calls")
check("npu_mode SDPA result", rel(y.detach(), ref.detach()) < 3e-6)

mha = torch.nn.MultiheadAttention(256, 8, batch_first=True)
x = torch.randn(4, 128, 256)
want, _ = mha(x, x, x, need_weights=False)
calls.clear()
with rt.npu_mode():
    got, _ = mha(x, x, x, need_weights=False)
    got.sum().backward()
check("MultiheadAttention result (fp16 projections)", rel(got.detach(), want.detach()) < 5e-3, f"{rel(got.detach(), want.detach()):.1e}")
check("MultiheadAttention uses the CPU kernel", len(calls) >= 2, f"{len(calls)} calls")
attn._lib = orig_lib

print("ALL PASS" if not failures else f"FAILURES: {failures}")
sys.exit(1 if failures else 0)
