"""Fused SGD / Adam / AdamW against torch.optim: parameters and state after many steps, state_dict interchange,
schedulers, hooks, closures, version counters and the fall-back paths."""
import copy
import itertools
import sys

import torch
import torch.nn as nn

import rk3588_torch as rt
from rk3588_torch import optim

if not rt.npu_available():
    print("SKIP: no NPU")
    sys.exit(0)

torch.manual_seed(0)
failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    if not ok or "-v" in sys.argv:
        print(f"{'PASS' if ok else 'FAIL'}  {name} {detail}", flush=True)


def rel(a, b):
    return ((a.double() - b.double()).norm() / (b.double().norm() + 1e-30)).item()


SHAPES = [(1000, 777), (16384,), (16385,), (3,), (1,), (64, 64, 3, 3), (50000,), (7, 11), ()]


def make(dtype, channels_last=False):
    torch.manual_seed(1)
    ps = [nn.Parameter(torch.randn(s).to(dtype)) for s in SHAPES]
    if channels_last:
        ps[5] = nn.Parameter(ps[5].detach().contiguous(memory_format=torch.channels_last))
    return ps


def grads(step, dtype, ps):
    torch.manual_seed(100 + step)
    out = []
    for p in ps:
        g = torch.randn(p.shape).to(dtype) * 0.1
        if p.dim() == 4 and not p.is_contiguous():
            g = g.contiguous(memory_format=torch.channels_last)
        out.append(g)
    return out


def drive(opt, ps, dtype, steps, skip=()):
    for s in range(steps):
        for i, (p, g) in enumerate(zip(ps, grads(s, dtype, ps))):
            p.grad = None if (s % 3 == 1 and i in skip) else g
        opt.step()


configs = [("SGD", dict(lr=0.1)), ("SGD", dict(lr=0.05, momentum=0.9)),
           ("SGD", dict(lr=0.05, momentum=0.9, weight_decay=0.01)),
           ("SGD", dict(lr=0.05, momentum=0.9, nesterov=True, weight_decay=0.1)),
           ("SGD", dict(lr=0.05, momentum=0.8, dampening=0.3)), ("SGD", dict(lr=0.05, weight_decay=0.1)),
           ("SGD", dict(lr=0.05, momentum=0.9, maximize=True)),
           ("Adam", dict(lr=1e-2)), ("Adam", dict(lr=1e-2, weight_decay=0.1)),
           ("Adam", dict(lr=1e-2, betas=(0.8, 0.95), eps=1e-6, maximize=True)),
           ("AdamW", dict(lr=1e-2)), ("AdamW", dict(lr=1e-2, weight_decay=0.0)),
           ("AdamW", dict(lr=1e-2, weight_decay=0.2, maximize=True))]
def reference_step(kind, kw, ps, state, gs, step_counts):
    """torch.optim's single-tensor formulas computed in fp32, every stored value rounded to the parameter's dtype
    (what a fused kernel must do for bf16; torch itself also rounds between the intermediate ops)."""
    lr, wd = kw["lr"], kw.get("weight_decay", 0.01 if kind == "AdamW" else 0.0)
    sign = -1.0 if kw.get("maximize") else 1.0
    for i, (p, g) in enumerate(zip(ps, gs)):
        if g is None:
            continue
        dt = p.dtype
        v, d = p.float(), g.float() * sign
        if kind == "SGD":
            mu, damp = kw.get("momentum", 0.0), kw.get("dampening", 0.0)
            if wd:
                d = d + wd * v
            if mu:
                buf = d.clone() if i not in state else state[i].float() * mu + (1 - damp) * d
                state[i] = buf.to(dt)
                buf = state[i].float()
                d = d + mu * buf if kw.get("nesterov") else buf
            ps[i] = (v - lr * d).to(dt)
        else:
            b1, b2 = kw.get("betas", (0.9, 0.999))
            eps = kw.get("eps", 1e-8)
            if wd:
                if kind == "AdamW":
                    v = v * (1 - lr * wd)
                else:
                    d = d + wd * v
            m, s2 = state.get(i, (torch.zeros_like(p), torch.zeros_like(p)))
            m, s2 = m.float(), s2.float()
            m = (m + (1 - b1) * (d - m)).to(dt)
            s2 = (s2 * b2 + (1 - b2) * d * d).to(dt)
            state[i] = (m, s2)
            step_counts[i] = t = step_counts.get(i, 0) + 1
            denom = s2.float().sqrt() / (1 - b2 ** t) ** 0.5 + eps
            ps[i] = (v - lr / (1 - b1 ** t) * (m.float() / denom)).to(dt)


worst_all = {}
for (kind, kw), dtype, cl in itertools.product(configs, (torch.float32, torch.bfloat16), (False, True)):
    if cl and kw != dict(lr=1e-2) and kw != dict(lr=0.05, momentum=0.9):
        continue
    a, b = make(dtype, cl), make(dtype, cl)
    oa = getattr(optim, kind)(a, **kw)
    ob = getattr(torch.optim, kind)(b, foreach=False, **kw)
    steps, skip = 12, (3, 6)
    drive(oa, a, dtype, steps, skip)
    drive(ob, b, dtype, steps, skip)
    sa, sb = oa.state_dict(), ob.state_dict()
    same_keys = sa["state"].keys() == sb["state"].keys() and all(sa["state"][k].keys() == sb["state"][k].keys()
                                                                 for k in sa["state"])
    check(f"{kind} {kw} {dtype}: state_dict layout", same_keys)
    for k in sa["state"] if same_keys else ():
        for name, v in sa["state"][k].items():
            u = sb["state"][k][name]
            if v is None or u is None:
                check("state None", v is None and u is None)
                continue
            check(f"{kind} {dtype} state[{k}][{name}] shape", v.dtype == u.dtype and v.shape == u.shape)
            if dtype == torch.float32:
                check(f"{kind} state[{k}][{name}]", rel(v, u) < 1e-5, f"{rel(v, u):.1e}")
    if dtype == torch.float32:
        want, tol = [y.detach() for y in b], 2e-6
    else:
        want = [y.detach() for y in make(dtype, cl)]
        ref_state, counts = {}, {}
        for s in range(steps):
            gs = [None if (s % 3 == 1 and i in skip) else g for i, g in enumerate(grads(s, dtype, want))]
            reference_step(kind, kw, want, ref_state, gs, counts)
        tol = 2e-4              # a rare last-bit rounding difference on a one-element tensor
    worst = max(rel(x.detach(), y) for x, y in zip(a, want))
    check(f"{kind} {kw} {dtype} cl={cl}: params", worst < tol, f"{worst:.1e}")
    worst_all[(kind, dtype)] = max(worst_all.get((kind, dtype), 0), worst)
for (kind, dtype), w in worst_all.items():
    ref_name = "torch.optim" if dtype == torch.float32 else "the exact fp32 formulas rounded once"
    print(f"ok    {kind} {dtype}: worst parameter difference from {ref_name} {w:.1e}", flush=True)

# checkpoints move both ways, mid-training
for kind in ("SGD", "Adam", "AdamW"):
    kw = dict(lr=1e-2, momentum=0.9) if kind == "SGD" else dict(lr=1e-2)
    a, b = make(torch.float32), make(torch.float32)
    o1 = getattr(optim, kind)(a, **kw)
    o2 = getattr(torch.optim, kind)(b, **kw)
    drive(o1, a, torch.float32, 4)
    drive(o2, b, torch.float32, 4)
    n1 = getattr(torch.optim, kind)(a, **kw)
    n1.load_state_dict(copy.deepcopy(o1.state_dict()))
    n2 = getattr(optim, kind)(b, **kw)
    n2.load_state_dict(copy.deepcopy(o2.state_dict()))
    drive(n1, a, torch.float32, 4)
    drive(n2, b, torch.float32, 4)
    worst = max(rel(x, y) for x, y in zip(a, b))
    check(f"{kind}: checkpoint interchange", worst < 3e-6, f"{worst:.1e}")
print("ok    checkpoint interchange")

# accelerate(), schedulers, hooks, closures, tensor lr, param groups
model = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 1))
ref = copy.deepcopy(model)
oa = rt.optim.accelerate(torch.optim.AdamW([{"params": model[0].parameters(), "lr": 3e-3},
                                            {"params": model[2].parameters(), "weight_decay": 0.0}], lr=1e-2))
ob = torch.optim.AdamW([{"params": ref[0].parameters(), "lr": 3e-3},
                        {"params": ref[2].parameters(), "weight_decay": 0.0}], lr=1e-2)
check("accelerate() class", type(oa) is rt.optim.AdamW and isinstance(oa, torch.optim.AdamW))
hooks = []
oa.register_step_pre_hook(lambda *a: hooks.append("pre"))
oa.register_step_post_hook(lambda *a: hooks.append("post"))
sa = torch.optim.lr_scheduler.CosineAnnealingLR(oa, 10)
sb = torch.optim.lr_scheduler.CosineAnnealingLR(ob, 10)
x, y = torch.randn(64, 32), torch.randn(64, 1)
for _ in range(8):
    losses = []
    for m, o, s in ((model, oa, sa), (ref, ob, sb)):
        def closure(m=m, o=o):
            o.zero_grad()
            loss = (m(x) - y).pow(2).mean()
            loss.backward()
            return loss
        losses.append(o.step(closure))
        s.step()
    check("closure loss", abs(losses[0].item() - losses[1].item()) < 1e-4)
check("scheduler + groups", max(rel(p, q) for p, q in zip(model.parameters(), ref.parameters())) < 1e-5)
check("step hooks run once per step", hooks == ["pre", "post"] * 8, str(len(hooks)))
try:
    o = torch.optim.SGD(model.parameters(), lr=0.1)
    torch.optim.lr_scheduler.StepLR(o, 1)
    rt.optim.accelerate(o)
    wrapped = "step" in o.__dict__
    check("accelerate() after a scheduler is refused when step is wrapped", not wrapped)
except RuntimeError:
    pass

# autograd sees the parameter change: a saved parameter used after step() must raise
p = nn.Parameter(torch.randn(100, 100))
o = optim.SGD([p], lr=0.1)
out = (p * p).sum()
p.grad = torch.ones_like(p)
v = p._version
o.step()
check("version counter bumped", p._version > v)
try:
    out.backward()
    check("stale saved parameter detected", False)
except RuntimeError:
    pass

# the packed-weight cache never serves a pre-step weight
from rk3588_torch import ops, wcache  # noqa: E402
wcache.clear()
ops.MIN_MACS = 0
lin = nn.Linear(512, 512)
o = optim.SGD(lin.parameters(), lr=0.5)
x = torch.randn(64, 512)
with rt.npu_mode():
    for s in range(6):
        with torch.no_grad():
            for _ in range(3):
                got = lin(x)
        want = x @ lin.weight.detach().t() + lin.bias.detach()
        check(f"cache after optimizer step {s}", rel(got, want) < 3e-3, f"{rel(got, want):.1e}")
        for q in lin.parameters():
            q.grad = torch.randn_like(q) * 0.1
        o.step()
print("ok    accelerate(), schedulers, hooks, closures, versions")

# anything not covered runs torch's own step
for kw in (dict(lr=1e-2, amsgrad=True),):
    a, b = make(torch.float32)[:3], make(torch.float32)[:3]
    oa, ob = optim.AdamW(a, **kw), torch.optim.AdamW(b, **kw)
    for s in range(3):
        for p, q in zip(a, b):
            p.grad = torch.ones_like(p) * (s + 1)
            q.grad = p.grad.clone()
        oa.step()
        ob.step()
    check("amsgrad falls back", all(torch.equal(p, q) for p, q in zip(a, b)))
a, b = nn.Parameter(torch.randn(50, dtype=torch.float64)), None
b = nn.Parameter(a.detach().clone())
oa, ob = optim.SGD([a], lr=0.1, momentum=0.9), torch.optim.SGD([b], lr=0.1, momentum=0.9)
for _ in range(3):
    a.grad = torch.ones_like(a)
    b.grad = torch.ones_like(b)
    oa.step()
    ob.step()
check("float64 falls back", torch.equal(a, b))
print("ok    fall-backs")

print("ALL PASS" if not failures else f"FAILURES: {failures}")
sys.exit(1 if failures else 0)
