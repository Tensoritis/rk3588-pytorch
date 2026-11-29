"""LayerNorm / GroupNorm / InstanceNorm / softmax / log-softmax / cross-entropy / attention-softmax kernels against
PyTorch (computed in fp64), forward and every gradient, fp32 and bf16; routing through npu_mode() and convert()."""
import itertools
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

import rk3588_torch as rt
from rk3588_torch import norm, ops

if not rt.npu_available():
    print("SKIP: no NPU")
    sys.exit(0)

torch.manual_seed(0)
norm.MIN_ELEMS = 1
failures = 0
TOL = {torch.float32: 3e-6, torch.bfloat16: 6e-3}
F64 = torch.float64


def rel(a, b):
    return ((a.double() - b.double()).norm() / (b.double().norm() + 1e-30)).item()


def check(name, ok, detail=""):
    global failures
    failures += not ok
    if not ok or "-v" in sys.argv:
        print(f"{'PASS' if ok else 'FAIL'}  {name} {detail}", flush=True)


def compare(name, ours, ref, inputs, dtype, tol=None):
    """ours(*inputs) vs ref(*inputs in fp64): output and the gradient of every input that requires grad."""
    tol = tol or TOL[dtype]
    a = [None if t is None else t.clone().requires_grad_(t.is_floating_point()) for t in inputs]
    b = [None if t is None else (t.double().requires_grad_() if t.is_floating_point() else t) for t in inputs]
    ya = ours(*a)
    if ya is None:
        check(name + ": kernel declined", False)
        return 0.0
    yb = ref(*b)
    cot = torch.randn_like(yb) / max(1, yb.numel()) ** 0.5
    ya.backward(cot.to(ya.dtype))
    yb.backward(cot.to(ya.dtype).double())
    worst = rel(ya.detach(), yb.detach())
    check(name + " output", worst < tol and ya.dtype == (inputs[0].dtype) and ya.shape == yb.shape, f"{worst:.1e}")
    for i, (x, y) in enumerate(zip(a, b)):
        if x is None or not x.is_floating_point():
            continue
        e = rel(x.grad, y.grad)
        absolute = (x.grad.double() - y.grad).abs().max().item()
        gtol = tol * (30 if dtype == torch.float32 else 3)
        check(f"{name} grad[{i}]", x.grad.dtype == x.dtype and (e < gtol or absolute < 1e-9), f"{e:.1e}")
        worst = max(worst, min(e, 1.0) if absolute >= 1e-9 else 0)
    return worst


# ------------------------------------------------------------------ LayerNorm
w_all = {}
for dtype in (torch.float32, torch.bfloat16):
    worst = 0.0
    for shape, nd in (((64, 768), 1), ((3, 7, 130), 1), ((2, 5000), 1), ((8, 16, 12, 12), 3), ((1, 9000), 1),
                      ((4000, 5), 1), ((2, 3, 4, 257), 2), ((300000, 1 * 4), 1)):
        x = torch.randn(shape).to(dtype) * 2 + 0.7
        ns = shape[-nd:]
        wt, bs = (torch.randn(ns) * 0.2 + 1).to(dtype), (torch.randn(ns) * 0.2).to(dtype)
        for use_w, use_b in ((True, True), (True, False), (False, False)):
            worst = max(worst, compare(f"layer_norm {shape} {dtype} w={use_w} b={use_b}",
                                       lambda x_, w_, b_: norm.layer_norm(x_, ns, w_, b_, 1e-5),
                                       lambda x_, w_, b_: F.layer_norm(x_, ns, w_, b_, 1e-5),
                                       [x, wt if use_w else None, bs if use_b else None], dtype))
    print(f"ok    layer_norm {dtype}: worst {worst:.1e}", flush=True)
    # ------------------------------------------------------------------ GroupNorm / InstanceNorm
    worst = 0.0
    for (N, C, spatial), G in itertools.product(((2, 32, (28, 28)), (1, 64, (56, 56)), (8, 128, (7, 7)),
                                                 (3, 96, (50,)), (4, 64, ()), (1, 320, (64, 64)), (2, 32, (4, 9, 9))),
                                                (1, 8, 32)):
        if C % G or (not spatial and C // G < 2):
            continue
        x = torch.randn(N, C, *spatial).to(dtype) * 1.5 - 2.0
        wt, bs = (torch.randn(C) * 0.2 + 1).to(dtype), (torch.randn(C) * 0.2).to(dtype)
        for use in (True, False):
            worst = max(worst, compare(f"group_norm {(N, C, *spatial)} G={G} {dtype} affine={use}",
                                       lambda x_, w_, b_: norm.group_norm(x_, G, w_, b_),
                                       lambda x_, w_, b_: F.group_norm(x_, G, w_, b_),
                                       [x, wt if use else None, bs if use else None], dtype))
    x = torch.randn(4, 24, 40, 40).to(dtype)
    wt, bs = torch.randn(24).to(dtype), torch.randn(24).to(dtype)
    worst = max(worst, compare(f"instance_norm {dtype}",
                               lambda x_, w_, b_: norm.instance_norm(x_, None, None, w_, b_),
                               lambda x_, w_, b_: F.instance_norm(x_, None, None, w_, b_), [x, wt, bs], dtype))
    print(f"ok    group_norm / instance_norm {dtype}: worst {worst:.1e}", flush=True)
    # a large mean with a small spread must not cancel
    x = torch.randn(4, 4096) * 0.01 + 100.0
    if dtype == torch.float32:
        got = norm.layer_norm(x, (4096,))
        check("layer_norm large mean", rel(got, F.layer_norm(x.double(), (4096,))) < 2e-3)
    # ------------------------------------------------------------------ softmax / log_softmax
    worst = 0.0
    for shape in ((64, 100), (2, 3, 50, 50), (1, 151936), (3000, 7), (5, 1), (17, 33)):
        x = (torch.randn(shape) * 3).to(dtype)
        for name, ours, ref in (("softmax", norm.softmax, torch.softmax),
                                ("log_softmax", norm.log_softmax, torch.log_softmax)):
            worst = max(worst, compare(f"{name} {shape} {dtype}", lambda x_: ours(x_, -1), lambda x_: ref(x_, -1),
                                       [x], dtype, tol=5e-6 if dtype == torch.float32 else None))
    print(f"ok    softmax / log_softmax {dtype}: worst {worst:.1e}", flush=True)
    # ------------------------------------------------------------------ cross entropy
    worst = 0.0
    for (rows, V), smooth, reduction in itertools.product(((64, 1000), (5, 32), (300, 151936 // 16), (4096, 10),
                                                           (1, 17)),
                                                          (0.0, 0.1), ("mean", "sum", "none")):
        logits = (torch.randn(rows, V) * 4).to(dtype)
        target = torch.randint(V, (rows,))
        if rows > 4:
            target[::3] = -100
        ours = lambda x_: norm.cross_entropy(x_, target, ignore_index=-100, reduction=reduction, label_smoothing=smooth)
        ref = lambda x_: F.cross_entropy(x_, target, ignore_index=-100, reduction=reduction, label_smoothing=smooth)
        worst = max(worst, compare(f"cross_entropy {rows}x{V} smooth={smooth} {reduction} {dtype}", ours, ref,
                                   [logits], dtype, tol=2e-5 if dtype == torch.float32 else 1e-2))
    logits, target = torch.randn(2, 21, 40, 40).to(dtype), torch.randint(21, (2, 40, 40))
    for reduction in ("mean", "none"):
        worst = max(worst, compare(f"cross_entropy segmentation {reduction} {dtype}",
                                   lambda x_: norm.cross_entropy(x_, target, reduction=reduction),
                                   lambda x_: F.cross_entropy(x_, target, reduction=reduction), [logits], dtype,
                                   tol=2e-5 if dtype == torch.float32 else 1e-2))
    print(f"ok    cross_entropy {dtype}: worst {worst:.1e}", flush=True)

# special values, as PyTorch handles them
x = torch.randn(6, 64)
x[0, 3] = float("-inf")
x[1] = float("-inf")
x[2, 5] = float("inf")
x[3, 7] = float("nan")
for name, ours, ref in (("softmax", norm.softmax, torch.softmax), ("log_softmax", norm.log_softmax, torch.log_softmax)):
    got, want = ours(x, -1), ref(x, -1)
    check(f"{name} with inf / nan", torch.allclose(got, want, equal_nan=True, atol=1e-6))
check("all-ignored batch is nan", torch.isnan(norm.cross_entropy(torch.randn(8, 16), torch.full((8,), -100))))
try:
    norm.cross_entropy(torch.randn(8, 16), torch.full((8,), 16))
    check("out-of-range target raises", False)
except IndexError:
    pass
y = norm.layer_norm(torch.cat([torch.full((1, 64), float("nan")), torch.randn(1, 64)]), (64,))
check("layer_norm keeps nan in its row", torch.isnan(y[0]).all() and torch.isfinite(y[1]).all())
print("ok    special values", flush=True)

# ------------------------------------------------------------------ attention softmax
worst = 0.0
for out_dtype, (B, L, S), causal, mask_kind in itertools.product(
        (torch.float32, torch.bfloat16), ((8, 50, 50), (4, 1, 300), (6, 40, 90), (2, 700, 700)), (False, True),
        (None, "bool", "float", "bool_b", "float_row")):
    s = torch.randn(B, L, S) * 5
    mask = None
    if mask_kind and mask_kind.startswith("bool"):
        mask = torch.rand((B, 1, S) if mask_kind == "bool_b" else (B, L, S)) > 0.2
        mask[..., 0] = True
    elif mask_kind:
        mask = torch.randn((L, S) if mask_kind == "float_row" else (B, L, S))
        if mask_kind == "float_row":
            mask = mask.expand(B, L, S)
    scale = 0.25
    a = s.clone().requires_grad_()
    p = norm.attention_softmax(a, mask, scale, causal, out_dtype)
    b = s.double().requires_grad_()
    z = b * scale
    if causal:
        z = z.masked_fill(~torch.ones(L, S, dtype=torch.bool).tril(), float("-inf"))
    if mask is not None:
        z = z.masked_fill(~mask, float("-inf")) if mask.dtype == torch.bool else z + mask.double()
    q = torch.softmax(z, -1)
    cot = torch.randn(B, L, S) / (L * S) ** 0.5
    p.backward(cot.to(out_dtype))
    q.backward(cot.to(out_dtype).double())
    e, eg = rel(p.detach(), q.detach()), rel(a.grad, b.grad)
    tol = 3e-6 if out_dtype == torch.float32 else 6e-3
    check(f"attention_softmax {B}x{L}x{S} causal={causal} mask={mask_kind} {out_dtype}",
          e < tol and eg < tol * 10 and p.dtype == out_dtype, f"{e:.1e} grad {eg:.1e}")
    worst = max(worst, e / tol)
print(f"ok    attention_softmax: worst error / tolerance {worst:.2f}", flush=True)

# ------------------------------------------------------------------ double backward (gradient penalties)
for name, fn in (("layer_norm", lambda x_: norm.layer_norm(x_, (64,))),
                 ("group_norm", lambda x_: norm.group_norm(x_.reshape(4, 16, 4), 4).reshape(4, 64)),
                 ("softmax", lambda x_: norm.softmax(x_, -1)),
                 ("log_softmax", lambda x_: norm.log_softmax(x_, -1)),
                 ("cross_entropy", lambda x_: norm.cross_entropy(x_, torch.arange(4)))):
    x0 = torch.randn(4, 64)
    res = []
    for use_ref in (False, True):
        x = x0.clone().requires_grad_()
        if use_ref:
            ref = {"layer_norm": lambda v: F.layer_norm(v, (64,)),
                   "group_norm": lambda v: F.group_norm(v.reshape(4, 16, 4), 4).reshape(4, 64),
                   "softmax": lambda v: v.softmax(-1), "log_softmax": lambda v: v.log_softmax(-1),
                   "cross_entropy": lambda v: F.cross_entropy(v, torch.arange(4))}[name]
            y = ref(x)
        else:
            y = fn(x)
        torch.manual_seed(9)
        weight = torch.randn(y.shape)
        # not y**2: a normalized output has a fixed sum of squares, so its second derivative would be pure noise
        (g,) = torch.autograd.grad((y * weight).pow(3).sum() if y.dim() else y.pow(3), x, create_graph=True)
        g.pow(2).sum().backward()
        res.append(x.grad)
    check(f"double backward {name}", rel(res[0], res[1]) < 1e-4, f"{rel(res[0], res[1]):.1e}")
print("ok    double backward", flush=True)


# ------------------------------------------------------------------ routing: npu_mode() and convert()
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Linear(64, 256)
        self.ln = nn.LayerNorm(256)
        self.conv = nn.Conv2d(3, 64, 3, padding=1)
        self.gn = nn.GroupNorm(8, 64)
        self.inorm = nn.InstanceNorm2d(64, affine=True)
        self.head = nn.Linear(256, 500)
        self.loss = nn.CrossEntropyLoss(label_smoothing=0.05)

    def forward(self, tok, img, target):
        h = self.ln(self.emb(tok))
        a = F.softmax(h @ h.transpose(-1, -2) / 16, dim=-1) @ h
        v = self.inorm(torch.tanh(self.gn(self.conv(img))))   # (without tanh the biases before inorm have zero gradient)
        # an off-grid average: the full spatial mean of a normalized map is constant (zero gradient)
        a = a + v[:, :, ::3, ::5].mean((2, 3)).repeat(1, 4)[:, None, :]
        z = self.head(a)
        return (self.loss(z.reshape(-1, 500), target) + F.log_softmax(z, -1)[..., :7].mean()
                + a.softmax(-1)[..., 0].sum() * 0.1)


torch.manual_seed(3)
net = Net()
tok, img, tgt = torch.randn(8, 64, 64), torch.randn(8, 3, 40, 40), torch.randint(500, (512,))
ref = net(tok, img, tgt)
ref.backward()
grads = {n: p.grad.clone() for n, p in net.named_parameters()}
calls = []
real = norm._lib


def spy():
    lib = real()
    calls.append(1)
    return lib


norm._lib = spy
ops.MIN_MACS = 0
for label, use_mode in (("npu_mode()", True), ("convert()", False)):
    net.zero_grad()
    calls.clear()
    if use_mode:
        with rt.npu_mode():
            out = net(tok, img, tgt)
            out.backward()
    else:
        model = rt.convert(net)
        check("convert swaps norm modules", type(model.ln) is norm.NPULayerNorm and
              type(model.gn) is norm.NPUGroupNorm and type(model.loss) is norm.NPUCrossEntropyLoss)
        out = model(tok, img, tgt)
        out.backward()
    check(f"{label}: loss", abs(out.item() - ref.item()) < 1e-3 * abs(ref.item()), f"{out.item()} vs {ref.item()}")
    errs = {n: rel(p.grad, grads[n]) for n, p in net.named_parameters()}
    worst = max(errs.values())
    check(f"{label}: gradients", worst < 2e-2, " ".join(f"{n}={e:.1e}" for n, e in errs.items() if e >= 2e-2))
    check(f"{label}: used the kernels", len(calls) >= 6, f"{len(calls)} kernel calls")
    print(f"ok    {label}: {len(calls)} kernel calls, worst grad rel {worst:.1e}", flush=True)
norm._lib = real

print("ALL PASS" if not failures else f"FAILURES: {failures}")
sys.exit(1 if failures else 0)
