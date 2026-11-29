"""End-to-end timings per model architecture: one training step (forward, backward, optimizer) and inference.

    PYTHONPATH=<tree> OMP_NUM_THREADS=3 python3 bench/bench_arch.py [mlp resnet18 gpt unet] [--infer-only] [--progress]

Runs unchanged against older versions of the library (it uses the newer features only when they exist), so two
checkouts can be compared. Every model also reports its loss next to a pure PyTorch run of the same step."""
import copy
import statistics
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import rk3588_torch as rk
from rk3588_torch import ops

torch.set_num_threads(3)
NEW = hasattr(rk, "optimize_for_inference")


class Block(nn.Module):
    def __init__(self, i, o, s=1):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o)
        self.conv2, self.bn2 = nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o)
        self.relu = nn.ReLU(inplace=True)
        self.down = None if s == 1 and i == o else nn.Sequential(nn.Conv2d(i, o, 1, s, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        y = self.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y)) + (x if self.down is None else self.down(x))
        return self.relu(y)


class ResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                                  nn.MaxPool2d(3, 2, 1))
        layers, c = [], 64
        for o, s in ((64, 1), (128, 2), (256, 2), (512, 2)):
            layers += [Block(c, o, s), Block(o, o)]
            c = o
        self.body, self.fc = nn.Sequential(*layers), nn.Linear(512, 1000)

    def forward(self, x):
        return self.fc(self.body(self.stem(x)).mean((2, 3)))


class GPTBlock(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.ln1, self.qkv, self.proj = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, L, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, L, d))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab=8000, d=512, h=8, n=4):
        super().__init__()
        self.emb, self.pos = nn.Embedding(vocab, d), nn.Embedding(1024, d)
        self.blocks = nn.Sequential(*[GPTBlock(d, h) for _ in range(n)])
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, vocab, bias=False)

    def forward(self, t):
        x = self.emb(t) + self.pos(torch.arange(t.shape[1]))
        return self.head(self.ln(self.blocks(x)))


class UNetBlock(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, i), nn.Conv2d(i, o, 3, 1, 1)
        self.n2, self.c2 = nn.GroupNorm(8, o), nn.Conv2d(o, o, 3, 1, 1)
        self.skip = nn.Identity() if i == o else nn.Conv2d(i, o, 1)

    def forward(self, x):
        h = self.c1(F.silu(self.n1(x)))
        return self.c2(F.silu(self.n2(h))) + self.skip(x)


class UNet(nn.Module):
    """A small diffusion-style UNet (GroupNorm + SiLU)."""

    def __init__(self, c=64):
        super().__init__()
        self.inp = nn.Conv2d(4, c, 3, 1, 1)
        self.d1, self.down1 = UNetBlock(c, c), nn.Conv2d(c, 2 * c, 3, 2, 1)
        self.d2, self.down2 = UNetBlock(2 * c, 2 * c), nn.Conv2d(2 * c, 4 * c, 3, 2, 1)
        self.mid = UNetBlock(4 * c, 4 * c)
        self.up2, self.u2 = nn.ConvTranspose2d(4 * c, 2 * c, 4, 2, 1), UNetBlock(4 * c, 2 * c)
        self.up1, self.u1 = nn.ConvTranspose2d(2 * c, c, 4, 2, 1), UNetBlock(2 * c, c)
        self.out = nn.Conv2d(c, 4, 3, 1, 1)

    def forward(self, x):
        a = self.d1(self.inp(x))
        b = self.d2(self.down1(a))
        m = self.mid(self.down2(b))
        y = self.u2(torch.cat([self.up2(m), b], 1))
        y = self.u1(torch.cat([self.up1(y), a], 1))
        return self.out(y)


def mlp():
    return nn.Sequential(nn.Linear(784, 2048), nn.ReLU(), nn.Linear(2048, 2048), nn.BatchNorm1d(2048), nn.ReLU(),
                         nn.Linear(2048, 10))


def mse(m, x, y):
    return F.mse_loss(m(x), y)


def ce(m, x, y):
    return F.cross_entropy(m(x), y)


def lm_loss(m, x, y):
    z = m(x)
    return F.cross_entropy(z.reshape(-1, z.shape[-1]), y.reshape(-1))


CASES = {
    "mlp": (mlp, lambda: (torch.randn(256, 784), torch.randint(10, (256,))), ce, lambda: (torch.randn(1, 784),)),
    "resnet18": (ResNet18, lambda: (torch.randn(8, 3, 128, 128), torch.randint(1000, (8,))), ce,
                 lambda: (torch.randn(1, 3, 224, 224),)),
    "gpt": (GPT, lambda: (torch.randint(8000, (4, 256)), torch.randint(8000, (4, 256))), lm_loss,
            lambda: (torch.randint(8000, (1, 256)),)),
    "unet": (UNet, lambda: (torch.randn(2, 4, 64, 64), torch.randn(2, 4, 64, 64)), mse,
             lambda: (torch.randn(1, 4, 64, 64),)),
}


def median_ms(fn, reps, nap=0.3):
    v = []
    for _ in range(reps):
        s = time.perf_counter()
        fn()
        v.append((time.perf_counter() - s) * 1e3)
        time.sleep(nap)
    return statistics.median(v)


for name in ([a for a in sys.argv[1:] if not a.startswith("--")] or CASES):
    make, batch, loss_fn, infer_inputs = CASES[name]
    torch.manual_seed(0)
    base = make()
    x, y = batch()
    # pure PyTorch reference loss of the first step
    ops.set_enabled(False)
    with torch.no_grad():
        ref = loss_fn(copy.deepcopy(base).train(), x, y).item()
    ops.set_enabled(True)

    model = rk.convert(copy.deepcopy(base)).train()
    opt_cls = rk.optim.AdamW if NEW else torch.optim.AdamW
    opt = opt_cls(model.parameters(), lr=1e-4)
    first = []

    def step():
        opt.zero_grad(set_to_none=True)
        with rk.npu_mode():
            loss = loss_fn(model, x, y)
            loss.backward()
        opt.step()
        first.append(loss.item())

    def progress(what):
        if "--progress" in sys.argv:
            print(f"  .. {name}: {what} ({time.perf_counter() - T0:.0f} s)", flush=True)

    T0 = time.perf_counter()
    progress("reference done")
    infer_only = "--infer-only" in sys.argv
    if not infer_only:
        step()
    progress("step 1")
    if not infer_only:
        step()
        progress("step 2")
    train_ms = float("nan") if infer_only else median_ms(step, 5)
    train_note = "" if infer_only else f"first loss {first[0]:.4f} (PyTorch {ref:.4f}), loss after {len(first)} steps {first[-1]:.4f}"

    progress("training done")
    # inference
    torch.manual_seed(1)
    inp = infer_inputs()
    net = copy.deepcopy(base).eval()
    ops.set_enabled(False)
    with torch.no_grad():
        want = net(*inp)
    cpu_ms = median_ms(lambda: torch.no_grad()(net)(*inp), 3)
    ops.set_enabled(True)
    fast = rk.optimize_for_inference(net, inp) if NEW else rk.convert(net).eval()

    def infer():
        with torch.inference_mode(), rk.npu_mode():
            return fast(*inp)

    for _ in range(3):
        out = infer()
    infer_ms = median_ms(infer, 7, 0.15)
    err = ((out.double() - want.double()).norm() / want.double().norm()).item()
    print(f"{name:<9} train step {train_ms:8.1f} ms | inference {infer_ms:7.1f} ms (pure PyTorch CPU {cpu_ms:7.1f} ms) "
          f"output rel {err:.1e} | {train_note} | NPU {'ok' if ops.is_enabled() else 'DISABLED'}, "
          f"fallbacks {ops.stats()['fallbacks']}", flush=True)
    ops.set_enabled(True)
    del model, fast, net, base, opt
