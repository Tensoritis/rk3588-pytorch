"""Small-batch NEON matmul (rk3588_torch/fastmm.py) and the native LSTM / GRU recurrence against PyTorch computed
in fp64: odd sizes (tail loops), strided and transposed operands, bf16 / fp16, routing, gradients, RNN cells.

    python3 tests/test_cpumm.py
"""
import copy
import itertools
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import rk3588_torch as rt  # noqa: E402
from rk3588_torch import fastmm, ops, rnn  # noqa: E402

if not rt.npu_available():
    print("SKIP: no NPU")
    sys.exit(0)

torch.manual_seed(0)
fails = checks = 0
D = torch.float64


def rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()


def check(name, ok, detail=""):
    global fails, checks
    checks += 1
    fails += not ok
    if not ok or "-v" in sys.argv:
        print(f"{'PASS' if ok else 'FAIL'}  {name} {detail}", flush=True)


TOL = {torch.float32: 5e-6, torch.bfloat16: 6e-3, torch.float16: 2e-3}

# ---- the kernel itself: every leftover size of M, N, K, both layouts, all three weight types ----
for dt in (torch.float32, torch.bfloat16, torch.float16):
    worst = 0.0
    for M, K, N in itertools.product((1, 2, 3, 4, 5, 7, 9), (1, 3, 4, 7, 8, 9, 31, 64), (1, 2, 3, 4, 5, 9, 33)):
        a, w = torch.randn(M, K).to(dt), torch.randn(N, K).to(dt)
        bias = torch.randn(N).to(dt)
        ref = a.double() @ w.double().t()
        for got, want in ((fastmm.run(a, w.t(), bias), ref + bias.double()),         # dot layout + bias
                          (fastmm.run(a, w.t().contiguous()), ref)):                # axpy layout
            worst = max(worst, ((got.double() - want).abs().max() / (a.abs().double() @ w.abs().double().t()
                                                                       + 1).max()).item())
    check(f"kernel {dt} all tail sizes", worst < 5e-7, f"worst {worst:.1e}")

# large enough to use the thread pool, split over N and over M
for M, K, N in ((1, 1536, 5000), (3, 700, 4099), (64, 300, 301), (200, 257, 7), (1, 9000, 33), (65, 33, 2050)):
    for dt in (torch.float32, torch.bfloat16):
        a, w, wt = torch.randn(M, K).to(dt), torch.randn(N, K).to(dt), torch.randn(K, N).to(dt)
        check(f"parallel dot {M}x{K}x{N} {dt}", rel(fastmm.run(a, w.t()), a.double() @ w.double().t()) < 2e-6)
        check(f"parallel axpy {M}x{K}x{N} {dt}", rel(fastmm.run(a, wt), a.double() @ wt.double()) < 2e-6)

# strided / non-contiguous operands
big = torch.randn(12, 80)
w = torch.randn(40, 80)
for name, a, b in (("row-strided a", big[::2, :40], torch.randn(40, 33)),
                   ("column-strided a", big[:3, ::2], torch.randn(40, 33)),
                   ("expanded a", big[:1, :40].expand(5, -1), torch.randn(40, 33)),
                   ("b with both strides", big[:3, :40], torch.randn(80, 66)[::2, ::2]),
                   ("row-strided b", big[:3, :40], torch.randn(80, 33)[::2])):
    check(name, rel(fastmm.run(a, b), a.double() @ b.double()) < 2e-6)

# non-finite values propagate like PyTorch
a, w = torch.randn(1, 64), torch.randn(100, 64)
a[0, 7] = float("nan")
check("nan propagates", torch.isnan(fastmm.run(a, w.t())).all().item())
a[0, 7] = 0
w[5, 3] = float("inf")
a[0, 3] = 2.0
check("inf propagates", fastmm.run(a, w.t())[0, 5].item() == float("inf"))

# ---- the public wrappers and routing ----
for dt in (torch.float32, torch.bfloat16, torch.float16):
    for shape in ((300,), (1, 300), (2, 3, 300)):
        x, w, b = torch.randn(*shape).to(dt), torch.randn(200, 300).to(dt), torch.randn(200).to(dt)
        ref = F.linear(x.double(), w.double(), b.double())
        with torch.no_grad():
            y = fastmm.linear(x, w, b)
        check(f"linear {shape} {dt}", y is not None and y.dtype == dt and y.shape == ref.shape
              and rel(y, ref) < TOL[dt])
        with torch.inference_mode(), rt.npu_mode(calibrate=False):
            y = F.linear(x, w, b)
        check(f"routed linear {shape} {dt}", y.dtype == dt and rel(y, ref) < TOL[dt])
    a, bb = torch.randn(1, 256).to(dt), torch.randn(256, 2000).to(dt)
    with torch.inference_mode(), rt.npu_mode(calibrate=False):
        y = a @ bb
    check(f"routed matmul {dt}", y.dtype == dt and rel(y, a.double() @ bb.double()) < TOL[dt])

x, w = torch.randn(1, 64), torch.randn(32, 64, requires_grad=True)
check("declines when a gradient is needed", fastmm.linear(x, w) is None)
with torch.no_grad():
    check("takes it under no_grad", fastmm.linear(x, w) is not None)
check("declines mixed dtypes", fastmm.linear(x.bfloat16(), w.detach()) is None)
check("declines many rows", fastmm.linear(torch.randn(1000, 64), w.detach()) is None)
check("declines wrong shapes", fastmm.linear(torch.randn(1, 63), w.detach()) is None)
with rt.npu_mode(calibrate=False):
    y = F.linear(x, w)
    y.sum().backward()
check("gradient still flows under npu_mode", w.grad is not None and rel(w.grad, x.expand(32, 64)) < 1e-5)
with torch.no_grad():
    try:
        torch.vmap(lambda v: F.linear(v, w))(torch.randn(3, 64))
        with rt.npu_mode(calibrate=False):
            y = torch.vmap(lambda v: F.linear(v, w))(torch.randn(3, 1, 64))
        check("vmap under npu_mode", y.shape == (3, 1, 32))
    except Exception as e:  # noqa: BLE001
        check("vmap under npu_mode", False, str(e)[:200])

# converted modules, with fused ReLU, outside npu_mode
net = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 64))
fast = rt.convert(copy.deepcopy(net))
x = torch.randn(1, 128)
with torch.no_grad():
    check("converted Sequential, batch 1", rel(fast(x), net.double()(x.double())) < 5e-6)

# ---- native recurrence: forward, final states and every gradient against PyTorch in fp64 ----
for cell, H, B, T, bidir, bias in itertools.product((nn.LSTM, nn.GRU), (7, 64, 130), (1, 5), (1, 13),
                                                    (False, True), (True, False)):
    if not bias and (H != 64 or T != 13):
        continue
    ref = cell(33, H, 2, batch_first=True, bidirectional=bidir, bias=bias)
    m = rt.convert(copy.deepcopy(ref))
    ref = ref.double()
    nd = 2 if bidir else 1
    x = torch.randn(B, T, 33)
    h0 = torch.randn(2 * nd, B, H)
    hx = (h0, torch.randn_like(h0)) if cell is nn.LSTM else h0
    leaves = lambda t, d: tuple(v.to(d).requires_grad_() for v in t) if isinstance(t, tuple) else t.to(d).requires_grad_()  # noqa: E731,E501
    xr, xm = x.double().requires_grad_(), x.clone().requires_grad_()
    hr, hm = leaves(hx, D), leaves(hx, torch.float32)
    or_, sr = ref(xr, hr)
    om, sm = m(xm, hm)
    sr = sr if isinstance(sr, tuple) else (sr,)
    sm = sm if isinstance(sm, tuple) else (sm,)
    cot = [torch.randn_like(t) for t in (or_,) + sr]
    gr = torch.autograd.grad((or_,) + sr, [xr, *(hr if isinstance(hr, tuple) else (hr,)), *ref.parameters()], cot)
    gm = torch.autograd.grad((om,) + sm, [xm, *(hm if isinstance(hm, tuple) else (hm,)), *m.parameters()],
                             [c.float() for c in cot])
    fwd = max(rel(a, b) for a, b in zip((om,) + sm, (or_,) + sr))
    bwd = max(rel(a, b) for a, b in zip(gm, gr))
    check(f"{cell.__name__} H={H} B={B} T={T} bidir={bidir} bias={bias}", fwd < 5e-6 and bwd < 3e-3,
          f"forward {fwd:.1e} grads {bwd:.1e}")

# bf16 recurrence
for cell in (nn.LSTM, nn.GRU):
    ref = cell(40, 96, batch_first=True).bfloat16()
    m = rt.convert(copy.deepcopy(ref))
    x = torch.randn(2, 20, 40).bfloat16()
    with torch.no_grad():
        want = ref.double()(x.double())[0]
        got = m(x)[0]
    check(f"bf16 {cell.__name__}", got.dtype == torch.bfloat16 and rel(got, want) < 2e-2, f"{rel(got, want):.1e}")

# streaming (one step at a time, state fed back) equals the whole sequence
m = rt.convert(nn.GRU(24, 48, 2, batch_first=True))
x = torch.randn(1, 30, 24)
with torch.inference_mode():
    whole, _ = m(x)
    h, parts = None, []
    for t in range(30):
        o, h = m(x[:, t:t + 1], h)
        parts.append(o)
check("streaming matches full sequence", rel(torch.cat(parts, 1), whole) < 2e-6)

# cells
for cell, B, unbatched in ((nn.LSTMCell, 1, False), (nn.LSTMCell, 6, False), (nn.GRUCell, 1, False),
                           (nn.GRUCell, 6, False), (nn.LSTMCell, 1, True), (nn.GRUCell, 1, True)):
    ref = cell(50, 70)
    m = rt.convert(copy.deepcopy(ref))
    assert type(m) in (rnn.NPULSTMCell, rnn.NPUGRUCell)
    ref = ref.double()
    shape = (50,) if unbatched else (B, 50)
    xs = [torch.randn(shape) for _ in range(4)]

    def roll(mod, d):
        hx = None
        for x in xs:
            hx = mod(x.to(d), hx)
        return hx if isinstance(hx, tuple) else (hx,)
    sr, sm = roll(ref, D), roll(m, torch.float32)
    sum(s.sum() for s in sr).backward()
    sum(s.sum() for s in sm).backward()
    errs = [rel(a, b) for a, b in zip(sm, sr)] + [rel(a.grad, b.grad) for a, b in zip(m.parameters(),
                                                                                      ref.parameters())]
    check(f"{cell.__name__} B={B} unbatched={unbatched}", max(errs) < 3e-3 and sm[0].shape == sr[0].shape,
          f"{max(errs):.1e}")
    with torch.no_grad():
        sm2 = roll(m, torch.float32)
    check(f"{cell.__name__} B={B} no_grad", max(rel(a, b) for a, b in zip(sm2, sr)) < 5e-6)

# the Python loop and the C loop agree
m = rt.convert(nn.LSTM(31, 57, batch_first=True))
x = torch.randn(3, 17, 31)
with torch.no_grad():
    a = m(x)[0]
    rnn.NATIVE = False
    b = m(x)[0]
    rnn.NATIVE = True
check("native vs Python loop", rel(a, b) < 2e-6)

# npu_mode() takes over torch.lstm / torch.gru / the cells for unconverted modules, forward and backward
native_calls = []
orig = rnn._native_forward
rnn._native_forward = lambda *a: native_calls.append(1) or orig(*a)
for cell, bidir, bf, bias in itertools.product((nn.LSTM, nn.GRU), (False, True), (False, True), (True, False)):
    ref = cell(20, 36, 2, batch_first=bf, bidirectional=bidir, bias=bias)
    m = copy.deepcopy(ref)
    ref = ref.double()
    x = torch.randn(3, 11, 20) if bf else torch.randn(11, 3, 20)
    xr, xm = x.double().requires_grad_(), x.clone().requires_grad_()
    or_, sr = ref(xr)
    native_calls.clear()
    with rt.npu_mode(calibrate=False):
        om, sm = m(xm)
        om.square().sum().backward()
    or_.square().sum().backward()
    sr, sm = [s if isinstance(s, tuple) else (s,) for s in (sr, sm)]
    err = max([rel(om, or_), rel(xm.grad, xr.grad)] + [rel(a, b) for a, b in zip(sm, sr)]
              + [rel(a.grad, b.grad) for a, b in zip(m.parameters(), ref.parameters())])
    check(f"npu_mode {cell.__name__} bidir={bidir} batch_first={bf} bias={bias}",
          err < 3e-3 and len(native_calls) == 2 * (1 + bidir), f"{err:.1e} native calls {len(native_calls)}")
for cell in (nn.LSTMCell, nn.GRUCell):
    ref = cell(20, 36)
    m = copy.deepcopy(ref)
    ref = ref.double()
    x = torch.randn(4, 20)
    native_calls.clear()
    with rt.npu_mode(calibrate=False):
        got = m(x, m(x))  if cell is nn.GRUCell else m(x, m(x))
    want = ref(x.double(), ref(x.double()))
    got, want = [g if isinstance(g, tuple) else (g,) for g in (got, want)]
    check(f"npu_mode {cell.__name__}", max(rel(a, b) for a, b in zip(got, want)) < 5e-6 and len(native_calls) == 2)
# what isn't covered must still run through PyTorch: PackedSequence, proj_size, unbatched, plain RNN
with rt.npu_mode(calibrate=False):
    packed = nn.utils.rnn.pack_padded_sequence(torch.randn(3, 6, 20), torch.tensor([6, 4, 2]), batch_first=True)
    for name, mod, inp in (("packed", nn.LSTM(20, 36, batch_first=True), packed),
                           ("proj_size", nn.LSTM(20, 36, proj_size=8), torch.randn(5, 2, 20)),
                           ("unbatched", nn.GRU(20, 36), torch.randn(5, 20)),
                           ("nn.RNN", nn.RNN(20, 36), torch.randn(5, 2, 20))):
        try:
            y = mod(inp)[0]
            with torch._C.DisableTorchFunction():
                w = mod(inp)[0]
            y, w = (y.data, w.data) if name == "packed" else (y, w)
            check(f"npu_mode {name} still works", rel(y, w) < 5e-6)
        except Exception as e:  # noqa: BLE001
            check(f"npu_mode {name} still works", False, str(e)[:200])
rnn._native_forward = orig

print(f"{checks - fails}/{checks} checks passed")
sys.exit(1 if fails else 0)
