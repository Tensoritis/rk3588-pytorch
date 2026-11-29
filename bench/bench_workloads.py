"""Workloads beyond the basic architecture zoo, each timed with plain PyTorch and with rk3588_torch:
LLM token-by-token decoding (KV cache) and prefill, LoRA fine-tuning, MobileNet, ViT, audio Conv1d+GRU,
recommender, and batch-size-1 inference.

    python bench/bench_workloads.py CASE MODE      CASE in CASES, MODE in torch | rk
"""
import math
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)
torch.manual_seed(0)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.variance_epsilon = eps

    def forward(self, x):
        t = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return (self.weight * x).to(t)


def rope(q, k, pos):
    d = q.shape[-1]
    inv = 1.0 / (10000 ** (torch.arange(0, d, 2).float() / d))
    f = torch.outer(pos.float(), inv)
    emb = torch.cat([f, f], -1)
    c, s = emb.cos().to(q.dtype), emb.sin().to(q.dtype)

    def rot(x):
        return torch.cat([-x[..., d // 2:], x[..., :d // 2]], -1)
    return q * c + rot(q) * s, k * c + rot(k) * s


class Block(nn.Module):
    def __init__(self, d, h, kvh, ff):
        super().__init__()
        self.h, self.kvh, self.hd = h, kvh, d // h
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, kvh * self.hd, bias=False)
        self.v = nn.Linear(d, kvh * self.hd, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.gate = nn.Linear(d, ff, bias=False)
        self.up = nn.Linear(d, ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)

    def forward(self, x, pos, cache):
        B, T, _ = x.shape
        y = self.n1(x)
        q = self.q(y).view(B, T, self.h, self.hd).transpose(1, 2)
        k = self.k(y).view(B, T, self.kvh, self.hd).transpose(1, 2)
        v = self.v(y).view(B, T, self.kvh, self.hd).transpose(1, 2)
        q, k = rope(q, k, pos)
        if cache is not None:
            if cache:
                k = torch.cat([cache[0], k], 2)
                v = torch.cat([cache[1], v], 2)
            cache[:] = [k, v]
        rep = self.h // self.kvh
        if rep > 1:
            k = k.repeat_interleave(rep, 1)
            v = v.repeat_interleave(rep, 1)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=T > 1)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, -1))
        y = self.n2(x)
        return x + self.down(F.silu(self.gate(y)) * self.up(y))


class LLM(nn.Module):
    """Llama-shaped decoder."""

    def __init__(self, V=16000, d=576, layers=8, h=9, kvh=3, ff=1536):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.blocks = nn.ModuleList(Block(d, h, kvh, ff) for _ in range(layers))
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, V, bias=False)
        with torch.no_grad():
            for p in self.parameters():
                if p.dim() == 2:
                    p.normal_(0, 0.02)

    def forward(self, ids, caches=None, start=0, last_only=False):
        x = self.emb(ids)
        pos = torch.arange(start, start + ids.shape[1])
        for i, b in enumerate(self.blocks):
            x = b(x, pos, None if caches is None else caches[i])
        if last_only:
            x = x[:, -1:]
        return self.head(self.norm(x))


class LoRALinear(nn.Module):
    def __init__(self, base, r=8):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.a = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.b = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x.float(), self.a), self.b).to(x.dtype)


class InvRes(nn.Module):
    def __init__(self, i, o, s, t):
        super().__init__()
        m = i * t
        self.res = s == 1 and i == o
        layers = []
        if t != 1:
            layers += [nn.Conv2d(i, m, 1, bias=False), nn.BatchNorm2d(m), nn.ReLU6()]
        layers += [nn.Conv2d(m, m, 3, s, 1, groups=m, bias=False), nn.BatchNorm2d(m), nn.ReLU6(),
                   nn.Conv2d(m, o, 1, bias=False), nn.BatchNorm2d(o)]
        self.f = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.f(x) if self.res else self.f(x)


def mobilenet_v2():
    cfg = [(1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2), (6, 64, 4, 2), (6, 96, 3, 1), (6, 160, 3, 2), (6, 320, 1, 1)]
    layers = [nn.Conv2d(3, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU6()]
    c = 32
    for t, o, n, s in cfg:
        for i in range(n):
            layers.append(InvRes(c, o, s if i == 0 else 1, t))
            c = o
    layers += [nn.Conv2d(c, 1280, 1, bias=False), nn.BatchNorm2d(1280), nn.ReLU6(), nn.AdaptiveAvgPool2d(1),
               nn.Flatten(), nn.Linear(1280, 100)]
    return nn.Sequential(*layers)


class ViT(nn.Module):
    def __init__(self, d=384, h=6, n=6):
        super().__init__()
        self.patch = nn.Conv2d(3, d, 16, 16)
        self.pos = nn.Parameter(torch.zeros(1, 197, d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, h, d * 4, activation="gelu", batch_first=True, norm_first=True,
                                           dropout=0.0)
        self.enc = nn.TransformerEncoder(layer, n, enable_nested_tensor=False)
        self.head = nn.Linear(d, 100)

    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], 1) + self.pos
        return self.head(self.enc(x)[:, 0])


class Audio(nn.Module):
    """Conv1d stem + bidirectional GRU (keyword spotting / speech)."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(80, 256, 5, 2, 2), nn.GELU(), nn.Conv1d(256, 256, 5, 2, 2), nn.GELU())
        self.gru = nn.GRU(256, 256, 2, batch_first=True, bidirectional=True)
        self.out = nn.Linear(512, 64)

    def forward(self, x):
        return self.out(self.gru(self.stem(x).transpose(1, 2))[0])


class RecSys(nn.Module):
    def __init__(self):
        super().__init__()
        self.embs = nn.ModuleList(nn.Embedding(20000, 32) for _ in range(12))
        self.bot = nn.Sequential(nn.Linear(13, 256), nn.ReLU(), nn.Linear(256, 32))
        d = 13 * 32
        self.top = nn.Sequential(nn.Linear(d + 78, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 1))

    def forward(self, dense, ids):
        vs = [self.bot(dense)] + [e(ids[:, i]) for i, e in enumerate(self.embs)]
        s = torch.stack(vs, 1)
        inter = torch.bmm(s, s.transpose(1, 2))
        i, j = torch.triu_indices(13, 13, 1)
        return self.top(torch.cat([s.flatten(1), inter[:, i, j]], 1))


def timeit(fn, warm=2, n=6):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t) * 1000)
    ts.sort()
    return ts[len(ts) // 2], ts[0]


def llm_case(kind, dtype, rk):
    m = LLM().eval()
    if dtype != torch.float32:
        m = m.to(dtype)
    if kind == "prefill":
        ids = torch.randint(0, 16000, (1, 256))
        with torch.inference_mode():
            return timeit(lambda: m(ids, [[] for _ in m.blocks], 0, True), 2, 5)
    ids = torch.randint(0, 16000, (1, 64))
    caches = [[] for _ in m.blocks]
    state = {"n": 64}
    with torch.inference_mode():
        m(ids, caches, 0, True)
        tok = ids[:, -1:]

        def step():
            m(tok, caches, state["n"], True)
            state["n"] += 1
        return timeit(step, 4, 24)


def train_case(model, batch, loss_fn, lr=1e-4):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    if RK:
        from rk3588_torch import optim
        opt = optim.accelerate(opt)
    model.train()

    def step():
        opt.zero_grad(set_to_none=True)
        loss_fn(model(*batch)).backward()
        opt.step()
    return timeit(step)


def infer_case(model, batch):
    model.eval()
    if RK:
        import rk3588_torch as rt
        model = rt.optimize_for_inference(model, example_inputs=batch if len(batch) > 1 else batch[0])
    with torch.inference_mode():
        t0 = time.perf_counter()
        model(*batch)
        fast = time.perf_counter() - t0 < 0.02             # millisecond models need many runs to be stable
        return timeit(lambda: model(*batch), 30 if fast else 3, 100 if fast else 15)


def lora(dtype):
    m = LLM(V=8000, layers=4)
    if dtype != torch.float32:
        m = m.to(dtype)
    for p in m.parameters():
        p.requires_grad_(False)
    for b in m.blocks:
        b.q, b.v = LoRALinear(b.q), LoRALinear(b.v)
    ids = torch.randint(0, 8000, (4, 128))
    return train_case(m, (ids,), lambda o: F.cross_entropy(o[:, :-1].float().reshape(-1, 8000), ids[:, 1:].reshape(-1)))


def img(n, s=224):
    return torch.randn(n, 3, s, s)


CASES = {
    "llm_decode_fp32": lambda: llm_case("decode", torch.float32, RK),
    "llm_decode_bf16": lambda: llm_case("decode", torch.bfloat16, RK),
    "llm_decode_fp16": lambda: llm_case("decode", torch.float16, RK),
    "llm_prefill_fp32": lambda: llm_case("prefill", torch.float32, RK),
    "llm_prefill_bf16": lambda: llm_case("prefill", torch.bfloat16, RK),
    "lora_fp32": lambda: lora(torch.float32),
    "lora_bf16": lambda: lora(torch.bfloat16),
    "mbv2_train": lambda: train_case(mobilenet_v2(), (img(8, 160),), lambda o: o.logsumexp(1).mean()),
    "mbv2_infer1": lambda: infer_case(mobilenet_v2(), (img(1),)),
    "vit_train": lambda: train_case(ViT(), (img(8),), lambda o: o.logsumexp(1).mean()),
    "vit_infer1": lambda: infer_case(ViT(), (img(1),)),
    "audio_train": lambda: train_case(Audio(), (torch.randn(8, 80, 400),), lambda o: o.square().mean()),
    "audio_infer1": lambda: infer_case(Audio(), (torch.randn(1, 80, 400),)),
    "recsys_train": lambda: train_case(RecSys(), (torch.randn(256, 13), torch.randint(0, 20000, (256, 12))),
                                       lambda o: o.square().mean()),
    "recsys_infer1": lambda: infer_case(RecSys(), (torch.randn(1, 13), torch.randint(0, 20000, (1, 12)))),
}

if __name__ == "__main__":
    case, mode = sys.argv[1], sys.argv[2]
    RK = mode == "rk"
    if RK:
        import rk3588_torch as rt
        rt.enable()
    med, best = CASES[case]()
    extra = ""
    if RK:
        from rk3588_torch import ops
        s = ops.stats()
        extra = f" npu_calls={s['npu_calls']} fallbacks={s['fallbacks']} rejected={s['rejected_shapes']}"
    print(f"RESULT {case:18s} {mode:5s} median {med:8.1f} ms  best {best:8.1f}{extra}", flush=True)
    if "--profile" in sys.argv:
        with torch.profiler.profile() as prof:
            CASES[case]()
        print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=14))
