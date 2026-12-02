"""Third model zoo, sequence / audio / generative: diffusion (DDPM UNet, DiT), VQ-VAE, normalizing flow, CycleGAN
generator, RRDB super-resolution, SimCLR, ArcFace, MAE, state-space and recurrent LMs (Mamba, RWKV, S4D), T5 relative
bias (a learned attention bias), ALBERT (one layer shared N times), HiFi-GAN (overlapping ConvTranspose1d), keyword
spotting, WaveNet, Conformer, DeepSpeech2 + CTC, Conv-TasNet, PatchTST and N-BEATS.

Same method as test_zoo.py: one training step, CPU fp32 vs convert() + npu_mode(). See tests/zoo_common.py.

    python3 tests/test_zoo4_seq.py [--only mamba,hifigan] [--precision fp16|bf16] [--fake]
"""
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
import zoo_common as zc  # noqa: E402


def sinusoidal(t, dim):
    half = dim // 2
    f = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
    a = t.float()[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], -1)


# ---- generative vision -------------------------------------------------------------------------------------
class ResBlockT(nn.Module):
    def __init__(self, i, o, td):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, i), nn.Conv2d(i, o, 3, padding=1)
        self.t = nn.Linear(td, o)
        self.n2, self.c2 = nn.GroupNorm(8, o), nn.Conv2d(o, o, 3, padding=1)
        self.skip = nn.Conv2d(i, o, 1) if i != o else nn.Identity()

    def forward(self, x, te):
        h = self.c1(F.silu(self.n1(x))) + self.t(te)[:, :, None, None]
        return self.c2(F.silu(self.n2(h))) + self.skip(x)


class AttnBlock2d(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.n, self.qkv, self.proj, self.h = nn.GroupNorm(8, c), nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1), heads

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(B, 3, self.h, C // self.h, H * W).transpose(-1, -2).unbind(1)
        a = F.scaled_dot_product_attention(q, k, v).transpose(-1, -2).reshape(B, C, H, W)
        return x + self.proj(a)


class DDPMUNet(nn.Module):
    def __init__(self, c=32, td=64):
        super().__init__()
        self.td = td
        self.temb = nn.Sequential(nn.Linear(td, 4 * td), nn.SiLU(), nn.Linear(4 * td, td))
        self.inp = nn.Conv2d(3, c, 3, padding=1)
        self.d1, self.down = ResBlockT(c, c, td), nn.Conv2d(c, 2 * c, 3, 2, 1)
        self.mid1, self.attn, self.mid2 = ResBlockT(2 * c, 2 * c, td), AttnBlock2d(2 * c), ResBlockT(2 * c, 2 * c, td)
        self.up = nn.ConvTranspose2d(2 * c, c, 4, 2, 1)
        self.u1 = ResBlockT(2 * c, c, td)
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 3, 3, padding=1))

    def forward(self, x, t):
        te = self.temb(sinusoidal(t, self.td))
        h0 = self.d1(self.inp(x), te)
        h = self.mid2(self.attn(self.mid1(self.down(h0), te)), te)
        return self.out(self.u1(torch.cat([self.up(h), h0], 1), te))


class DiTBlock(nn.Module):
    """adaLN-Zero: the conditioning vector produces shift / scale / gate for both sublayers."""

    def __init__(self, c, heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(c, elementwise_affine=False), nn.LayerNorm(c, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(c, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(c, 4 * c), nn.GELU(approximate="tanh"), nn.Linear(4 * c, c))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(c, 6 * c))

    def forward(self, x, cvec):
        s1, c1, g1, s2, c2, g2 = self.ada(cvec)[:, None].chunk(6, -1)
        h = self.n1(x) * (1 + c1) + s1
        x = x + g1 * self.attn(h, h, h, need_weights=False)[0]
        return x + g2 * self.mlp(self.n2(x) * (1 + c2) + s2)


class DiTish(nn.Module):
    def __init__(self, c=96, patch=4, size=32):
        super().__init__()
        self.p, self.c = patch, c
        self.embed = nn.Conv2d(3, c, patch, patch)
        self.pos = nn.Parameter(0.02 * torch.randn(1, (size // patch) ** 2, c))
        self.t, self.y = nn.Sequential(nn.Linear(64, c), nn.SiLU(), nn.Linear(c, c)), nn.Embedding(11, c)
        self.blocks = nn.ModuleList([DiTBlock(c, 4) for _ in range(3)])
        self.final = nn.Linear(c, patch * patch * 3)

    def forward(self, x, t, y):
        B = x.shape[0]
        h = self.embed(x).flatten(2).transpose(1, 2) + self.pos
        cvec = self.t(sinusoidal(t, 64)) + self.y(y)
        for b in self.blocks:
            h = b(h, cvec)
        n = int(h.shape[1] ** 0.5)
        o = self.final(h).view(B, n, n, self.p, self.p, 3).permute(0, 5, 1, 3, 2, 4)
        return o.reshape(B, 3, n * self.p, n * self.p)


class VQVAEish(nn.Module):
    def __init__(self, c=32, codes=64):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(3, c, 4, 2, 1), nn.ReLU(), nn.Conv2d(c, c, 4, 2, 1), nn.ReLU(),
                                 nn.Conv2d(c, c, 3, 1, 1))
        self.book = nn.Embedding(codes, c)
        self.dec = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1), nn.ReLU(), nn.ConvTranspose2d(c, c, 4, 2, 1), nn.ReLU(),
                                 nn.ConvTranspose2d(c, 3, 4, 2, 1))

    def forward(self, x):
        z = self.enc(x)
        B, C, H, W = z.shape
        zf = z.permute(0, 2, 3, 1).reshape(-1, C)
        d = zf.pow(2).sum(1, keepdim=True) - 2 * zf @ self.book.weight.t() + self.book.weight.pow(2).sum(1)[None]
        q = self.book(d.argmin(1))
        commit = F.mse_loss(zf, q.detach()) * 0.25 + F.mse_loss(q, zf.detach())
        zq = (zf + (q - zf).detach()).view(B, H, W, C).permute(0, 3, 1, 2)         # straight-through estimator
        return self.dec(zq), commit


def vqvae_loss(out, x):
    rec, commit = out
    return F.mse_loss(rec, x) + commit


class RealNVPish(nn.Module):
    def __init__(self, dim=32, layers=4, hid=128):
        super().__init__()
        self.nets = nn.ModuleList([nn.Sequential(nn.Linear(dim // 2, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU(),
                                                 nn.Linear(hid, dim)) for _ in range(layers)])

    def forward(self, x):
        logdet = x.new_zeros(x.shape[0])
        for i, net in enumerate(self.nets):
            a, b = x.chunk(2, -1)
            if i % 2:
                a, b = b, a
            s, t = net(a).chunk(2, -1)
            s = torch.tanh(s)
            b = b * s.exp() + t
            logdet = logdet + s.sum(-1)
            x = torch.cat([b, a], -1) if i % 2 else torch.cat([a, b], -1)
        return x, logdet


def flow_nll(out, x):
    z, logdet = out
    return (0.5 * z.pow(2).sum(-1) - logdet).mean()


class CycleGANGen(nn.Module):
    def __init__(self, c=24, blocks=3):
        super().__init__()
        inn = lambda ch: nn.InstanceNorm2d(ch)  # noqa: E731
        layers = [nn.ReflectionPad2d(3), nn.Conv2d(3, c, 7), inn(c), nn.ReLU(),
                  nn.Conv2d(c, 2 * c, 3, 2, 1), inn(2 * c), nn.ReLU(), nn.Conv2d(2 * c, 4 * c, 3, 2, 1), inn(4 * c), nn.ReLU()]
        for _ in range(blocks):
            layers.append(CycleRes(4 * c))
        layers += [nn.ConvTranspose2d(4 * c, 2 * c, 3, 2, 1, output_padding=1), inn(2 * c), nn.ReLU(),
                   nn.ConvTranspose2d(2 * c, c, 3, 2, 1, output_padding=1), inn(c), nn.ReLU(), nn.ReflectionPad2d(3),
                   nn.Conv2d(c, 3, 7), nn.Tanh()]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class CycleRes(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.f = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3), nn.InstanceNorm2d(c), nn.ReLU(),
                               nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3), nn.InstanceNorm2d(c))

    def forward(self, x):
        return x + self.f(x)


class RDB(nn.Module):
    def __init__(self, c=24, g=12):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(c + i * g, g, 3, 1, 1) for i in range(3)])
        self.fuse = nn.Conv2d(c + 3 * g, c, 1)

    def forward(self, x):
        feats = [x]
        for cv in self.convs:
            feats.append(F.leaky_relu(cv(torch.cat(feats, 1)), 0.2))
        return x + 0.2 * self.fuse(torch.cat(feats, 1))


class RRDBNet(nn.Module):
    def __init__(self, c=24, blocks=2, scale=2):
        super().__init__()
        self.first = nn.Conv2d(3, c, 3, 1, 1)
        self.body = nn.Sequential(*[nn.Sequential(RDB(c), RDB(c), RDB(c)) for _ in range(blocks)])
        self.up = nn.Sequential(nn.Conv2d(c, c * scale * scale, 3, 1, 1), nn.PixelShuffle(scale), nn.LeakyReLU(0.2),
                                nn.Conv2d(c, 3, 3, 1, 1))

    def forward(self, x):
        f = self.first(x)
        return self.up(f + self.body(f))


class SimCLRNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1),
                                 nn.BatchNorm2d(64), nn.ReLU(), nn.Conv2d(64, 128, 3, 2, 1), nn.BatchNorm2d(128),
                                 nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.proj = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 64))

    def forward(self, x):
        return F.normalize(self.proj(self.enc(x)), dim=-1)


def nt_xent(z, x, tau=0.2):
    n = z.shape[0] // 2
    sim = z @ z.t() / tau
    sim = sim.masked_fill(torch.eye(2 * n, dtype=torch.bool), float("-inf"))
    tgt = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)])
    return F.cross_entropy(sim, tgt)


class ArcFaceNet(nn.Module):
    def __init__(self, classes=50, d=64):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.PReLU(32), nn.Conv2d(32, 64, 3, 2, 1),
                                 nn.BatchNorm2d(64), nn.PReLU(64), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, d))
        self.W = nn.Parameter(0.1 * torch.randn(classes, d))

    def forward(self, x):
        return F.linear(F.normalize(self.enc(x)), F.normalize(self.W))              # cosines


def arcface_loss(cos, x, y, s=30.0, m=0.5):
    theta = torch.acos(cos.clamp(-1 + 1e-6, 1 - 1e-6))
    target = torch.cos(theta + m)
    onehot = F.one_hot(y, cos.shape[1]).bool()
    return F.cross_entropy(s * torch.where(onehot, target, cos), y)


class MAEish(nn.Module):
    def __init__(self, c=64, dc=48, patch=8, size=32, ratio=0.75):
        super().__init__()
        self.p, self.n = patch, (size // patch) ** 2
        self.keep = int(self.n * (1 - ratio))
        self.embed = nn.Linear(patch * patch * 3, c)
        self.pos = nn.Parameter(0.02 * torch.randn(1, self.n, c))
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(c, 4, 2 * c, 0.0, batch_first=True, norm_first=True), 2)
        self.to_dec = nn.Linear(c, dc)
        self.mask_tok = nn.Parameter(torch.zeros(1, 1, dc))
        self.dpos = nn.Parameter(0.02 * torch.randn(1, self.n, dc))
        self.dec = nn.TransformerEncoder(nn.TransformerEncoderLayer(dc, 4, 2 * dc, 0.0, batch_first=True, norm_first=True), 1)
        self.pred = nn.Linear(dc, patch * patch * 3)

    def patchify(self, x):
        B, C, H, W = x.shape
        p = self.p
        return x.reshape(B, C, H // p, p, W // p, p).permute(0, 2, 4, 3, 5, 1).reshape(B, -1, p * p * C)

    def forward(self, img, noise):
        tok = self.patchify(img)
        order = noise.argsort(1)                                      # random permutation per sample
        keep = order[:, :self.keep]
        vis = torch.gather(self.embed(tok) + self.pos, 1, keep[..., None].expand(-1, -1, self.pos.shape[-1]))
        d = self.to_dec(self.enc(vis))
        full = self.mask_tok.expand(img.shape[0], self.n, -1).clone()
        full = full.scatter(1, keep[..., None].expand(-1, -1, d.shape[-1]), d)
        pred = self.pred(self.dec(full + self.dpos))
        mask = torch.ones(img.shape[0], self.n)
        mask.scatter_(1, keep, 0.0)
        return pred, tok, mask


def mae_loss(out, img, noise):
    pred, tok, mask = out
    return (((pred - tok) ** 2).mean(-1) * mask).sum() / mask.sum()


# ---- language-model style sequence mixers -----------------------------------------------------------------
class MambaBlock(nn.Module):
    def __init__(self, d=64, n=8, expand=2):
        super().__init__()
        e = d * expand
        self.n, self.e = n, e
        self.norm = nn.LayerNorm(d)
        self.inp = nn.Linear(d, 2 * e)
        self.conv = nn.Conv1d(e, e, 4, padding=3, groups=e)
        self.xproj = nn.Linear(e, 8 + 2 * n)
        self.dt = nn.Linear(8, e)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, n + 1, dtype=torch.float32)).repeat(e, 1))
        self.D = nn.Parameter(torch.ones(e))
        self.out = nn.Linear(e, d)

    def forward(self, x):
        B, L, _ = x.shape
        xz = self.inp(self.norm(x))
        u, z = xz.chunk(2, -1)
        u = F.silu(self.conv(u.transpose(1, 2))[..., :L].transpose(1, 2))
        dt_r, Bm, Cm = self.xproj(u).split([8, self.n, self.n], -1)
        dt = F.softplus(self.dt(dt_r))                                              # (B, L, e)
        A = -torch.exp(self.A_log)                                                  # (e, n)
        dA = torch.exp(dt[..., None] * A)                                           # (B, L, e, n)
        dBu = dt[..., None] * Bm[:, :, None, :] * u[..., None]
        h, ys = x.new_zeros(B, self.e, self.n), []
        for t in range(L):
            h = dA[:, t] * h + dBu[:, t]
            ys.append((h * Cm[:, t, None, :]).sum(-1))
        y = torch.stack(ys, 1) + u * self.D
        return x + self.out(y * F.silu(z))


class MambaLM(nn.Module):
    def __init__(self, vocab=1000, d=64, layers=2):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.Sequential(*[MambaBlock(d) for _ in range(layers)])
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, t):
        return self.head(self.blocks(self.emb(t)))


class RWKVBlock(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.r, self.k, self.v, self.o = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.decay = nn.Parameter(-torch.ones(d))
        self.bonus = nn.Parameter(torch.zeros(d))
        self.ck, self.cv = nn.Linear(d, 4 * d, bias=False), nn.Linear(4 * d, d, bias=False)

    def forward(self, x):
        h = self.n1(x)
        r, k, v = torch.sigmoid(self.r(h)), self.k(h), self.v(h)
        w = torch.exp(-torch.exp(self.decay))
        B, L, D = h.shape
        num, den, outs = x.new_zeros(B, D), x.new_zeros(B, D) + 1e-6, []
        for t in range(L):                                                          # the WKV recurrence
            kt = torch.exp(k[:, t].clamp(max=20))
            outs.append((num + torch.exp(self.bonus) * kt * v[:, t]) / (den + torch.exp(self.bonus) * kt))
            num, den = w * num + kt * v[:, t], w * den + kt
        x = x + self.o(r * torch.stack(outs, 1))
        return x + self.cv(F.relu(self.ck(self.n2(x))) ** 2)


class RWKVLM(nn.Module):
    def __init__(self, vocab=1000, d=64, layers=2):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.Sequential(*[RWKVBlock(d) for _ in range(layers)])
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, t):
        return self.head(self.blocks(self.emb(t)))


class T5Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.q, self.k, self.v, self.o = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.wi, self.wo = nn.Linear(d, 4 * d, bias=False), nn.Linear(4 * d, d, bias=False)

    def forward(self, x, bias):
        B, L, D = x.shape
        h = self.n1(x)
        sp = lambda t: t.view(B, L, self.h, D // self.h).transpose(1, 2)  # noqa: E731
        a = F.scaled_dot_product_attention(sp(self.q(h)), sp(self.k(h)), sp(self.v(h)), attn_mask=bias, scale=1.0)
        x = x + self.o(a.transpose(1, 2).reshape(B, L, D))
        return x + self.wo(F.relu(self.wi(self.n2(x))))


class T5ish(nn.Module):
    """Encoder with a learned relative-position bias, i.e. an attention mask that requires a gradient."""

    def __init__(self, vocab=1000, d=64, heads=4, buckets=16, layers=2):
        super().__init__()
        self.emb, self.rel = nn.Embedding(vocab, d), nn.Embedding(buckets, heads)
        self.blocks = nn.ModuleList([T5Block(d, heads) for _ in range(layers)])
        self.norm, self.head, self.buckets = nn.RMSNorm(d), nn.Linear(d, vocab, bias=False), buckets

    def forward(self, t):
        B, L = t.shape
        pos = torch.arange(L)
        rel = (pos[None, :] - pos[:, None]).abs().clamp(max=self.buckets - 1)
        bias = self.rel(rel).permute(2, 0, 1)[None]                                 # (1, h, L, L), requires grad
        x = self.emb(t)
        for b in self.blocks:
            x = b(x, bias)
        return self.head(self.norm(x))


class ALBERTish(nn.Module):
    """Factorized embedding and ONE transformer layer applied six times (shared weights)."""

    def __init__(self, vocab=1000, e=32, d=96, steps=6):
        super().__init__()
        self.emb, self.proj = nn.Embedding(vocab, e), nn.Linear(e, d)
        self.layer = nn.TransformerEncoderLayer(d, 4, 4 * d, 0.0, batch_first=True, activation="gelu")
        self.steps, self.head = steps, nn.Linear(d, 2)

    def forward(self, t):
        x = self.proj(self.emb(t))
        for _ in range(self.steps):
            x = self.layer(x)
        return self.head(x[:, 0])


# ---- audio ---------------------------------------------------------------------------------------------------
class HiFiGANGen(nn.Module):
    """Transposed-conv upsampling stages (kernel = 2 x stride, so the windows overlap) + dilated residual blocks."""

    def __init__(self, mel=40, c=64, ups=((8, 16), (4, 8))):
        super().__init__()
        self.pre = nn.Conv1d(mel, c, 7, padding=3)
        self.ups, self.res = nn.ModuleList(), nn.ModuleList()
        for s, k in ups:
            self.ups.append(nn.ConvTranspose1d(c, c // 2, k, s, (k - s) // 2))
            c //= 2
            self.res.append(nn.ModuleList([nn.Sequential(nn.Conv1d(c, c, 3, padding=d, dilation=d), nn.LeakyReLU(0.1),
                                                         nn.Conv1d(c, c, 3, padding=1)) for d in (1, 3)]))
        self.post = nn.Conv1d(c, 1, 7, padding=3)

    def forward(self, mel):
        x = self.pre(mel)
        for up, blocks in zip(self.ups, self.res):
            x = up(F.leaky_relu(x, 0.1))
            for b in blocks:
                x = x + b(F.leaky_relu(x, 0.1))
        return torch.tanh(self.post(F.leaky_relu(x, 0.1)))


class DSCNN(nn.Module):
    def __init__(self, classes=12, c=64):
        super().__init__()
        layers = [nn.Conv2d(1, c, (10, 4), (2, 2), (5, 1)), nn.BatchNorm2d(c), nn.ReLU()]
        for _ in range(4):
            layers += [nn.Conv2d(c, c, 3, padding=1, groups=c), nn.BatchNorm2d(c), nn.ReLU(), nn.Conv2d(c, c, 1),
                       nn.BatchNorm2d(c), nn.ReLU()]
        self.net, self.fc = nn.Sequential(*layers), nn.Linear(c, classes)

    def forward(self, x):
        return self.fc(self.net(x).mean((2, 3)))


class WaveNetish(nn.Module):
    def __init__(self, c=32, layers=8, vocab=64):
        super().__init__()
        self.inp = nn.Conv1d(1, c, 1)
        self.dil = nn.ModuleList([nn.Conv1d(c, 2 * c, 2, dilation=2 ** (i % 6)) for i in range(layers)])
        self.res = nn.ModuleList([nn.Conv1d(c, c, 1) for _ in range(layers)])
        self.skip = nn.ModuleList([nn.Conv1d(c, c, 1) for _ in range(layers)])
        self.out = nn.Sequential(nn.ReLU(), nn.Conv1d(c, c, 1), nn.ReLU(), nn.Conv1d(c, vocab, 1))

    def forward(self, x):
        h, skip = self.inp(x), 0
        for i, (d, r, s) in enumerate(zip(self.dil, self.res, self.skip)):
            pad = 2 ** (i % 6)
            z = d(F.pad(h, (pad, 0)))                                                # causal
            a, b = z.chunk(2, 1)
            g = torch.tanh(a) * torch.sigmoid(b)
            h, skip = h + r(g), skip + s(g)
        return self.out(skip)


class ConformerBlock(nn.Module):
    def __init__(self, d=64, heads=4, k=15):
        super().__init__()
        ff = lambda: nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.SiLU(), nn.Linear(4 * d, d))  # noqa: E731
        self.ff1, self.ff2 = ff(), ff()
        self.ln_a, self.attn = nn.LayerNorm(d), nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln_c, self.pw1 = nn.LayerNorm(d), nn.Conv1d(d, 2 * d, 1)
        self.dw, self.bn, self.pw2 = nn.Conv1d(d, d, k, padding=k // 2, groups=d), nn.BatchNorm1d(d), nn.Conv1d(d, d, 1)
        self.ln_o = nn.LayerNorm(d)

    def forward(self, x):
        x = x + 0.5 * self.ff1(x)
        h = self.ln_a(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        c = F.glu(self.pw1(self.ln_c(x).transpose(1, 2)), dim=1)
        x = x + self.pw2(F.silu(self.bn(self.dw(c)))).transpose(1, 2)
        return self.ln_o(x + 0.5 * self.ff2(x))


class ConformerCTC(nn.Module):
    def __init__(self, feat=40, d=64, vocab=30):
        super().__init__()
        self.sub = nn.Sequential(nn.Conv2d(1, 16, 3, 2, 1), nn.ReLU(), nn.Conv2d(16, 16, 3, 2, 1), nn.ReLU())
        self.proj = nn.Linear(16 * (feat // 4), d)
        self.blocks = nn.Sequential(ConformerBlock(d), ConformerBlock(d))
        self.out = nn.Linear(d, vocab)

    def forward(self, x):                                   # (B, T, feat)
        h = self.sub(x[:, None])
        B, C, T, Fq = h.shape
        h = self.proj(h.permute(0, 2, 1, 3).reshape(B, T, C * Fq))
        return self.out(self.blocks(h)).log_softmax(-1)


def ctc_loss_fn(logp, x, tgt):
    B, T, _ = logp.shape
    return F.ctc_loss(logp.transpose(0, 1), tgt, torch.full((B,), T, dtype=torch.long),
                      torch.full((B,), tgt.shape[1], dtype=torch.long), blank=0, zero_infinity=True)


class DeepSpeech2ish(nn.Module):
    def __init__(self, feat=40, vocab=30, hid=96):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(1, 16, (11, 5), (2, 2), (5, 2)), nn.BatchNorm2d(16), nn.Hardtanh(0, 20),
                                  nn.Conv2d(16, 16, (11, 5), (1, 2), (5, 2)), nn.BatchNorm2d(16), nn.Hardtanh(0, 20))
        self.rnn = nn.GRU(16 * (feat // 4), hid, num_layers=2, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hid, vocab)

    def forward(self, x):                                   # (B, T, feat)
        h = self.conv(x[:, None])
        B, C, T, Fq = h.shape
        h = h.permute(0, 2, 1, 3).reshape(B, T, C * Fq)
        return self.out(self.rnn(h)[0]).log_softmax(-1)


class ConvTasNetish(nn.Module):
    def __init__(self, n=64, k=16, hid=96, blocks=4, spk=2):
        super().__init__()
        self.spk, self.n = spk, n
        self.enc = nn.Conv1d(1, n, k, k // 2, bias=False)
        self.norm, self.bott = nn.GroupNorm(1, n), nn.Conv1d(n, 32, 1)
        self.tcn = nn.ModuleList([nn.Sequential(nn.Conv1d(32, hid, 1), nn.PReLU(), nn.GroupNorm(1, hid),
                                                nn.Conv1d(hid, hid, 3, padding=2 ** i, dilation=2 ** i, groups=hid),
                                                nn.PReLU(), nn.GroupNorm(1, hid), nn.Conv1d(hid, 32, 1))
                                  for i in range(blocks)])
        self.mask = nn.Conv1d(32, spk * n, 1)
        self.dec = nn.ConvTranspose1d(n, 1, k, k // 2, bias=False)

    def forward(self, wav):
        e = F.relu(self.enc(wav))
        h = self.bott(self.norm(e))
        for b in self.tcn:
            h = h + b(h)
        m = torch.sigmoid(self.mask(F.prelu(h, torch.tensor([0.25])))).view(e.shape[0], self.spk, self.n, -1)
        return torch.stack([self.dec(m[:, i] * e) for i in range(self.spk)], 1)


# ---- time series ---------------------------------------------------------------------------------------------
class PatchTSTish(nn.Module):
    def __init__(self, ctx=96, patch=16, stride=8, d=64, horizon=24, channels=7):
        super().__init__()
        self.patch, self.stride = patch, stride
        self.n = (ctx - patch) // stride + 1
        self.embed = nn.Linear(patch, d)
        self.pos = nn.Parameter(0.02 * torch.randn(1, self.n, d))
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, 0.0, batch_first=True, norm_first=True), 2)
        self.head = nn.Linear(self.n * d, horizon)

    def forward(self, x):                                   # (B, channels, ctx), channel independent
        B, C, _ = x.shape
        p = x.unfold(-1, self.patch, self.stride).reshape(B * C, self.n, self.patch)
        h = self.enc(self.embed(p) + self.pos)
        return self.head(h.flatten(1)).view(B, C, -1)


class NBeatsish(nn.Module):
    def __init__(self, ctx=48, horizon=12, width=128, blocks=4):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Sequential(nn.Linear(ctx, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                                                   nn.Linear(width, ctx + horizon)) for _ in range(blocks)])
        self.ctx = ctx

    def forward(self, x):
        res, forecast = x, 0
        for b in self.blocks:
            o = b(res)
            res, forecast = res - o[:, :self.ctx], forecast + o[:, self.ctx:]
        return forecast


class S4Dish(nn.Module):
    """Diagonal state-space layer: the convolution kernel is generated from (A, B, C, dt) and applied with the FFT."""

    def __init__(self, d=48, n=16, layers=2, vocab=64):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_S4DLayer(d, n) for _ in range(layers)])
        self.head = nn.Linear(d, vocab)

    def forward(self, t):
        x = self.emb(t)
        for l in self.layers:
            x = l(x)
        return self.head(x)


class _S4DLayer(nn.Module):
    def __init__(self, d, n):
        super().__init__()
        self.log_dt = nn.Parameter(torch.rand(d) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
        self.A_re = nn.Parameter(-0.5 * torch.ones(d, n))
        self.A_im = nn.Parameter(math.pi * torch.arange(n, dtype=torch.float32).repeat(d, 1))
        self.C = nn.Parameter(0.3 * torch.randn(d, n))
        self.D = nn.Parameter(torch.ones(d))
        self.norm, self.mix = nn.LayerNorm(d), nn.Linear(d, d)

    def forward(self, x):
        B, L, D = x.shape
        dt = self.log_dt.exp()[:, None]
        A = torch.complex(self.A_re, self.A_im) * dt                               # (D, N)
        Cb = self.C * (torch.exp(A) - 1) / torch.complex(self.A_re, self.A_im)
        k = 2 * (Cb[:, :, None] * torch.exp(A[:, :, None] * torch.arange(L)[None, None])).sum(1).real   # (D, L)
        u = self.norm(x).transpose(1, 2)
        y = torch.fft.irfft(torch.fft.rfft(u, 2 * L) * torch.fft.rfft(k, 2 * L), 2 * L)[..., :L] + u * self.D[:, None]
        return x + self.mix(F.gelu(y.transpose(1, 2)))


# ----------------------------------------------------------------------------------------------------------
def cases():
    rn, ri, ru = zc.make_rng(4)
    ce = zc.ce
    lm = lambda o, t: F.cross_entropy(o[:, :-1].reshape(-1, o.shape[-1]), t[:, 1:].reshape(-1))  # noqa: E731
    C = {}
    C["ddpm_unet"] = (lambda: DDPMUNet(), lambda: (rn(8, 3, 32, 32), ri(1000, 8)),
                      lambda o, x, t: F.mse_loss(o, x))
    C["dit_adaln"] = (lambda: DiTish(), lambda: (rn(8, 3, 32, 32), ri(1000, 8), ri(11, 8)),
                      lambda o, x, t, y: F.mse_loss(o, x))
    C["vqvae"] = (lambda: VQVAEish(), lambda: (rn(16, 3, 32, 32),), vqvae_loss)
    C["realnvp"] = (lambda: RealNVPish(), lambda: (rn(256, 32),), flow_nll)
    C["cyclegan_gen"] = (lambda: CycleGANGen(), lambda: (rn(4, 3, 64, 64),), lambda o, x: F.l1_loss(o, x))
    C["rrdb_sr"] = (lambda: RRDBNet(), lambda: (rn(4, 3, 24, 24), rn(4, 3, 48, 48)), lambda o, x, y: F.l1_loss(o, y))
    C["simclr"] = (lambda: SimCLRNet(), lambda: (rn(32, 3, 32, 32),), nt_xent)
    C["arcface"] = (lambda: ArcFaceNet(), lambda: (rn(32, 3, 32, 32), ri(50, 32)), arcface_loss)
    C["mae"] = (lambda: MAEish(), lambda: (rn(16, 3, 32, 32), ru(16, 16)), mae_loss)
    C["mamba"] = (lambda: MambaLM(), lambda: (ri(1000, 4, 48),), lm)
    C["rwkv"] = (lambda: RWKVLM(), lambda: (ri(1000, 4, 48),), lm)
    C["t5_relbias"] = (lambda: T5ish(), lambda: (ri(1000, 8, 64),), lm)
    C["albert_shared"] = (lambda: ALBERTish(), lambda: (ri(1000, 16, 64), ri(2, 16)), ce)
    C["hifigan_gen"] = (lambda: HiFiGANGen(), lambda: (rn(4, 40, 24),), lambda o, m: o.pow(2).mean())
    C["dscnn_kws"] = (lambda: DSCNN(), lambda: (rn(32, 1, 49, 10), ri(12, 32)), ce)
    C["wavenet"] = (lambda: WaveNetish(), lambda: (rn(4, 1, 512), ri(64, 4, 512)), lambda o, x, y: F.cross_entropy(o, y))
    C["conformer_ctc"] = (lambda: ConformerCTC(), lambda: (rn(4, 96, 40), ri(29, 4, 12) + 1), ctc_loss_fn)
    C["deepspeech2"] = (lambda: DeepSpeech2ish(), lambda: (rn(4, 96, 40), ri(29, 4, 12) + 1), ctc_loss_fn)
    C["convtasnet"] = (lambda: ConvTasNetish(), lambda: (rn(4, 1, 2048),), lambda o, x: F.l1_loss(o.sum(1), x))
    C["patchtst"] = (lambda: PatchTSTish(), lambda: (rn(16, 7, 96), rn(16, 7, 24)), lambda o, x, y: F.mse_loss(o, y))
    C["nbeats"] = (lambda: NBeatsish(), lambda: (rn(128, 48), rn(128, 12)), lambda o, x, y: F.mse_loss(o, y))
    C["s4d_fft"] = (lambda: S4Dish(), lambda: (ri(64, 8, 128),), lm)
    return C


N_IN = {"ddpm_unet": 2, "dit_adaln": 3, "mae": 2, "wavenet": 1, "conformer_ctc": 1, "deepspeech2": 1, "patchtst": 1,
        "nbeats": 1, "arcface": 1, "rrdb_sr": 1}

if __name__ == "__main__":
    zc.main(cases, N_IN, __doc__)
