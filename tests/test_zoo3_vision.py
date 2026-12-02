"""Third model zoo, vision: CNN and vision-transformer families that tests/test_zoo.py and tests/test_zoo2.py do not
cover (DenseNet, Inception, ShuffleNet, GhostNet, RepVGG, MobileNetV3, Xception, SqueezeNet, HRNet, PoolFormer,
PVT, CaiT, ConvMixer, YOLO-style CSP + decoupled head, RetinaNet focal loss, CenterNet, SegFormer, UNet++).

Same method as test_zoo.py: one training step, CPU fp32 vs convert() + npu_mode(). See tests/zoo_common.py.

    python3 tests/test_zoo3_vision.py [--only densenet,inception] [--precision fp16|bf16] [--fake]
"""
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
import zoo_common as zc  # noqa: E402


def cbr(i, o, k=3, s=1, p=None, g=1, act=nn.ReLU):
    p = k // 2 if p is None else p
    return nn.Sequential(nn.Conv2d(i, o, k, s, p, groups=g, bias=False), nn.BatchNorm2d(o), act())


class Head(nn.Module):
    def __init__(self, c, classes=10):
        super().__init__()
        self.fc = nn.Linear(c, classes)

    def forward(self, x):
        return self.fc(x.mean((2, 3)))


# ---- CNNs -------------------------------------------------------------------------------------------------
class DenseLayer(nn.Module):
    def __init__(self, c, g):
        super().__init__()
        self.f = nn.Sequential(nn.BatchNorm2d(c), nn.ReLU(), nn.Conv2d(c, 4 * g, 1, bias=False), nn.BatchNorm2d(4 * g),
                               nn.ReLU(), nn.Conv2d(4 * g, g, 3, padding=1, bias=False))

    def forward(self, x):
        return torch.cat([x, self.f(x)], 1)


class DenseNetish(nn.Module):
    def __init__(self):
        super().__init__()
        c, g = 32, 16
        layers = [nn.Conv2d(3, c, 3, padding=1, bias=False)]
        for _ in range(3):
            layers.append(DenseLayer(c, g))
            c += g
        layers += [nn.BatchNorm2d(c), nn.ReLU(), nn.Conv2d(c, c // 2, 1, bias=False), nn.AvgPool2d(2)]
        c //= 2
        for _ in range(3):
            layers.append(DenseLayer(c, g))
            c += g
        layers += [nn.BatchNorm2d(c), nn.ReLU()]
        self.body, self.head = nn.Sequential(*layers), Head(c)

    def forward(self, x):
        return self.head(self.body(x))


class InceptionBlock(nn.Module):
    """1x1 | 1x1 -> 3x3 | 1x1 -> 1x7 -> 7x1 | avgpool -> 1x1, concatenated (asymmetric kernels)."""

    def __init__(self, c):
        super().__init__()
        self.b1 = cbr(c, 16, 1)
        self.b2 = nn.Sequential(cbr(c, 16, 1), cbr(16, 24, 3))
        self.b3 = nn.Sequential(cbr(c, 16, 1), nn.Sequential(nn.Conv2d(16, 16, (1, 7), padding=(0, 3), bias=False),
                                                              nn.BatchNorm2d(16), nn.ReLU()),
                                nn.Sequential(nn.Conv2d(16, 24, (7, 1), padding=(3, 0), bias=False),
                                              nn.BatchNorm2d(24), nn.ReLU()))
        self.b4 = nn.Sequential(nn.AvgPool2d(3, 1, 1), cbr(c, 16, 1))

    def forward(self, x):
        return torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], 1)


class Inceptionish(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(cbr(3, 32, 3, 2), cbr(32, 48, 3))
        self.i1, self.i2 = InceptionBlock(48), InceptionBlock(80)
        self.pool, self.head = nn.MaxPool2d(3, 2, 1), Head(80)

    def forward(self, x):
        return self.head(self.i2(self.pool(self.i1(self.stem(x)))))


def channel_shuffle(x, g):
    n, c, h, w = x.shape
    return x.view(n, g, c // g, h, w).transpose(1, 2).reshape(n, c, h, w)


class ShuffleUnit(nn.Module):
    def __init__(self, c, stride=1):
        super().__init__()
        self.stride, h = stride, c // 2
        i = h if stride == 1 else c
        self.main = nn.Sequential(cbr(i, h, 1), nn.Conv2d(h, h, 3, stride, 1, groups=h, bias=False), nn.BatchNorm2d(h),
                                  cbr(h, h, 1))
        self.short = None if stride == 1 else nn.Sequential(
            nn.Conv2d(c, c, 3, stride, 1, groups=c, bias=False), nn.BatchNorm2d(c), cbr(c, h, 1))

    def forward(self, x):
        if self.stride == 1:
            a, b = x.chunk(2, 1)
            out = torch.cat([a, self.main(b)], 1)
        else:
            out = torch.cat([self.short(x), self.main(x)], 1)
        return channel_shuffle(out, 2)


class ShuffleNetish(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(cbr(3, 32, 3, 2), ShuffleUnit(32, 2), ShuffleUnit(32), ShuffleUnit(32),
                                 ShuffleUnit(32, 2), ShuffleUnit(32), ShuffleUnit(32))
        self.head = Head(32)

    def forward(self, x):
        return self.head(self.net(x))


class GhostModule(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.primary = cbr(i, o // 2, 1)
        self.cheap = nn.Sequential(nn.Conv2d(o // 2, o // 2, 3, 1, 1, groups=o // 2, bias=False),
                                   nn.BatchNorm2d(o // 2), nn.ReLU())

    def forward(self, x):
        y = self.primary(x)
        return torch.cat([y, self.cheap(y)], 1)


class GhostNetish(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(cbr(3, 16, 3, 2), GhostModule(16, 32), cbr(32, 32, 3, 2, g=32), GhostModule(32, 64),
                                 GhostModule(64, 64))
        self.head = Head(64)

    def forward(self, x):
        return self.head(self.net(x))


class RepVGGBlock(nn.Module):
    """Training-time form: 3x3 + 1x1 + identity branches, each with its own BatchNorm, summed."""

    def __init__(self, c, stride=1):
        super().__init__()
        self.b3 = nn.Sequential(nn.Conv2d(c, c, 3, stride, 1, bias=False), nn.BatchNorm2d(c))
        self.b1 = nn.Sequential(nn.Conv2d(c, c, 1, stride, 0, bias=False), nn.BatchNorm2d(c))
        self.bid = nn.BatchNorm2d(c) if stride == 1 else None

    def forward(self, x):
        y = self.b3(x) + self.b1(x)
        if self.bid is not None:
            y = y + self.bid(x)
        return F.relu(y)


class RepVGGish(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(cbr(3, 32, 3, 2), RepVGGBlock(32), RepVGGBlock(32, 2), RepVGGBlock(32),
                                 RepVGGBlock(32, 2), RepVGGBlock(32))
        self.head = Head(32)

    def forward(self, x):
        return self.head(self.net(x))


class SEHard(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.f1, self.f2 = nn.Conv2d(c, c // 4, 1), nn.Conv2d(c // 4, c, 1)

    def forward(self, x):
        s = F.relu(self.f1(x.mean((2, 3), keepdim=True)))
        return x * F.hardsigmoid(self.f2(s))


class MBV3Block(nn.Module):
    def __init__(self, i, e, o, k, s, se):
        super().__init__()
        self.use_res = s == 1 and i == o
        self.net = nn.Sequential(cbr(i, e, 1, act=nn.Hardswish), cbr(e, e, k, s, g=e, act=nn.Hardswish),
                                 SEHard(e) if se else nn.Identity(), nn.Conv2d(e, o, 1, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        y = self.net(x)
        return x + y if self.use_res else y


class MobileNetV3ish(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(cbr(3, 16, 3, 2, act=nn.Hardswish), MBV3Block(16, 16, 16, 3, 2, True),
                                 MBV3Block(16, 64, 24, 3, 2, False), MBV3Block(24, 72, 24, 3, 1, False),
                                 MBV3Block(24, 72, 40, 5, 2, True), MBV3Block(40, 120, 40, 5, 1, True),
                                 cbr(40, 96, 1, act=nn.Hardswish))
        self.head = Head(96)

    def forward(self, x):
        return self.head(self.net(x))


class SepConv(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(i, i, 3, 1, 1, groups=i, bias=False), nn.Conv2d(i, o, 1, bias=False),
                                 nn.BatchNorm2d(o))

    def forward(self, x):
        return self.net(x)


class XceptionBlock(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.main = nn.Sequential(nn.ReLU(), SepConv(i, o), nn.ReLU(), SepConv(o, o), nn.MaxPool2d(3, 2, 1))
        self.skip = nn.Sequential(nn.Conv2d(i, o, 1, 2, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        return self.main(x) + self.skip(x)


class Xceptionish(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(cbr(3, 32, 3, 2), cbr(32, 48, 3), XceptionBlock(48, 64), XceptionBlock(64, 96),
                                 SepConv(96, 128), nn.ReLU())
        self.head = Head(128)

    def forward(self, x):
        return self.head(self.net(x))


class Fire(nn.Module):
    def __init__(self, i, s, e):
        super().__init__()
        self.sq = nn.Sequential(nn.Conv2d(i, s, 1), nn.ReLU())
        self.e1, self.e3 = nn.Conv2d(s, e, 1), nn.Conv2d(s, e, 3, padding=1)

    def forward(self, x):
        s = self.sq(x)
        return F.relu(torch.cat([self.e1(s), self.e3(s)], 1))


class SqueezeNetish(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 48, 3, 2, 1), nn.ReLU(), nn.MaxPool2d(3, 2, 1), Fire(48, 16, 32),
                                 Fire(64, 16, 32), nn.MaxPool2d(3, 2, 1), Fire(64, 24, 48), Fire(96, 24, 48))
        self.head = Head(96)

    def forward(self, x):
        return self.head(self.net(x))


class HRNetish(nn.Module):
    """Two parallel resolutions exchanging features (nearest upsample + 1x1, strided conv) twice."""

    def __init__(self, c=24):
        super().__init__()
        self.stem = cbr(3, c, 3, 2)
        self.lo0 = cbr(c, 2 * c, 3, 2)
        self.hi = nn.ModuleList([cbr(c, c) for _ in range(2)])
        self.lo = nn.ModuleList([cbr(2 * c, 2 * c) for _ in range(2)])
        self.up = nn.ModuleList([nn.Conv2d(2 * c, c, 1) for _ in range(2)])
        self.down = nn.ModuleList([nn.Conv2d(c, 2 * c, 3, 2, 1) for _ in range(2)])
        self.head = Head(3 * c)

    def forward(self, x):
        h = self.stem(x)
        l = self.lo0(h)
        for i in range(2):
            h2, l2 = self.hi[i](h), self.lo[i](l)
            h = h2 + F.interpolate(self.up[i](l2), size=h2.shape[-2:], mode="nearest")
            l = l2 + self.down[i](h2)
        return self.head(torch.cat([h, F.interpolate(l, size=h.shape[-2:])], 1))


# ---- vision transformers ----------------------------------------------------------------------------------
class PoolFormerBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n1, self.n2 = nn.GroupNorm(1, c), nn.GroupNorm(1, c)
        self.pool = nn.AvgPool2d(3, 1, 1, count_include_pad=False)
        self.mlp = nn.Sequential(nn.Conv2d(c, 4 * c, 1), nn.GELU(), nn.Conv2d(4 * c, c, 1))
        self.ls1, self.ls2 = nn.Parameter(1e-1 * torch.ones(c, 1, 1)), nn.Parameter(1e-1 * torch.ones(c, 1, 1))

    def forward(self, x):
        n = self.n1(x)
        x = x + self.ls1 * (self.pool(n) - n)
        return x + self.ls2 * self.mlp(self.n2(x))


class PoolFormerish(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 48, 4, 4), PoolFormerBlock(48), PoolFormerBlock(48),
                                 nn.Conv2d(48, 96, 2, 2), PoolFormerBlock(96), PoolFormerBlock(96))
        self.head = Head(96)

    def forward(self, x):
        return self.head(self.net(x))


class SRAttention(nn.Module):
    """PVT / SegFormer spatial-reduction attention: K and V come from a strided-conv-reduced token map."""

    def __init__(self, c, heads, sr):
        super().__init__()
        self.h = heads
        self.q, self.kv, self.proj = nn.Linear(c, c), nn.Linear(c, 2 * c), nn.Linear(c, c)
        self.sr = nn.Conv2d(c, c, sr, sr) if sr > 1 else None
        self.norm = nn.LayerNorm(c) if sr > 1 else nn.Identity()

    def forward(self, x, H, W):
        B, N, C = x.shape
        q = self.q(x).view(B, N, self.h, C // self.h).transpose(1, 2)
        if self.sr is not None:
            x = self.norm(self.sr(x.transpose(1, 2).reshape(B, C, H, W)).flatten(2).transpose(1, 2))
        k, v = self.kv(x).view(B, -1, 2, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v)
        return self.proj(a.transpose(1, 2).reshape(B, N, C))


class PVTBlock(nn.Module):
    def __init__(self, c, heads, sr):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(c), nn.LayerNorm(c)
        self.attn = SRAttention(c, heads, sr)
        self.mlp = nn.Sequential(nn.Linear(c, 4 * c), nn.GELU(), nn.Linear(4 * c, c))

    def forward(self, x, H, W):
        x = x + self.attn(self.n1(x), H, W)
        return x + self.mlp(self.n2(x))


class PVTish(nn.Module):
    def __init__(self):
        super().__init__()
        self.pe1, self.pe2 = nn.Conv2d(3, 32, 4, 4), nn.Conv2d(32, 64, 2, 2)
        self.b1 = nn.ModuleList([PVTBlock(32, 1, 4), PVTBlock(32, 1, 4)])
        self.b2 = nn.ModuleList([PVTBlock(64, 2, 2), PVTBlock(64, 2, 2)])
        self.head = nn.Linear(64, 10)

    def forward(self, img):
        x = self.pe1(img)
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        for b in self.b1:
            x = b(x, H, W)
        x = self.pe2(x.transpose(1, 2).reshape(B, C, H, W))
        _, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        for b in self.b2:
            x = b(x, H, W)
        return self.head(x.mean(1))


class ClassAttention(nn.Module):
    """CaiT class-attention: one query (the class token) attends to the patch tokens."""

    def __init__(self, c, heads):
        super().__init__()
        self.h = heads
        self.q, self.k, self.v, self.proj = nn.Linear(c, c), nn.Linear(c, c), nn.Linear(c, c), nn.Linear(c, c)

    def forward(self, cls, x):
        B, N, C = x.shape
        z = torch.cat([cls, x], 1)
        sp = lambda t: t.view(B, -1, self.h, C // self.h).transpose(1, 2)  # noqa: E731
        a = F.scaled_dot_product_attention(sp(self.q(cls)), sp(self.k(z)), sp(self.v(z)))
        return self.proj(a.transpose(1, 2).reshape(B, 1, C))


class CaiTish(nn.Module):
    def __init__(self, c=64):
        super().__init__()
        self.embed = nn.Conv2d(3, c, 8, 8)
        self.sa = nn.ModuleList([nn.TransformerEncoderLayer(c, 4, 2 * c, 0.0, batch_first=True, norm_first=True)
                                 for _ in range(2)])
        self.cls = nn.Parameter(torch.zeros(1, 1, c))
        self.ca = nn.ModuleList([ClassAttention(c, 4) for _ in range(2)])
        self.ln = nn.ModuleList([nn.LayerNorm(c) for _ in range(2)])
        self.gamma = nn.Parameter(1e-1 * torch.ones(2, c))
        self.head = nn.Linear(c, 10)

    def forward(self, img):
        x = self.embed(img).flatten(2).transpose(1, 2)
        for b in self.sa:
            x = b(x)
        cls = self.cls.expand(x.shape[0], -1, -1)
        for i, (ca, ln) in enumerate(zip(self.ca, self.ln)):
            cls = cls + self.gamma[i] * ca(ln(cls), ln(x))
        return self.head(cls[:, 0])


class ConvMixerish(nn.Module):
    def __init__(self, c=64, depth=4):
        super().__init__()
        self.embed = nn.Sequential(nn.Conv2d(3, c, 4, 4), nn.GELU(), nn.BatchNorm2d(c))
        self.blocks = nn.Sequential(*[nn.Sequential(
            Residual(nn.Sequential(nn.Conv2d(c, c, 9, groups=c, padding=4), nn.GELU(), nn.BatchNorm2d(c))),
            nn.Conv2d(c, c, 1), nn.GELU(), nn.BatchNorm2d(c)) for _ in range(depth)])
        self.head = Head(c)

    def forward(self, x):
        return self.head(self.blocks(self.embed(x)))


class Residual(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.f = f

    def forward(self, x):
        return x + self.f(x)


# ---- detection / segmentation -----------------------------------------------------------------------------
class C2f(nn.Module):
    """YOLOv8's CSP block: split, a chain of bottlenecks whose outputs are all concatenated."""

    def __init__(self, i, o, n=2):
        super().__init__()
        self.h = o // 2
        self.cv1, self.cv2 = cbr(i, o, 1, act=nn.SiLU), cbr((2 + n) * self.h, o, 1, act=nn.SiLU)
        self.m = nn.ModuleList([nn.Sequential(cbr(self.h, self.h, 3, act=nn.SiLU), cbr(self.h, self.h, 3, act=nn.SiLU))
                                for _ in range(n)])

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        for m in self.m:
            y.append(y[-1] + m(y[-1]))
        return self.cv2(torch.cat(y, 1))


class YOLOish(nn.Module):
    """Backbone of C2f blocks and a decoupled head: class logits and DFL box distributions (reg_max bins)."""

    def __init__(self, nc=4, reg=8):
        super().__init__()
        self.reg = reg
        self.b = nn.Sequential(cbr(3, 16, 3, 2, act=nn.SiLU), cbr(16, 32, 3, 2, act=nn.SiLU), C2f(32, 32),
                               cbr(32, 64, 3, 2, act=nn.SiLU), C2f(64, 64))
        self.box = nn.Sequential(cbr(64, 32, 3, act=nn.SiLU), nn.Conv2d(32, 4 * reg, 1))
        self.cls = nn.Sequential(cbr(64, 32, 3, act=nn.SiLU), nn.Conv2d(32, nc, 1))

    def forward(self, x):
        f = self.b(x)
        return self.box(f).flatten(2), self.cls(f).flatten(2)


def yolo_loss(out, x):
    box, cls = out
    B, _, N = box.shape
    dist = box.view(B, 4, -1, N).softmax(2)                                   # DFL: expectation over the bins
    pred = (dist * torch.arange(dist.shape[2], dtype=dist.dtype).view(1, 1, -1, 1)).sum(2)
    tgt = torch.full_like(pred, 2.5)
    return F.smooth_l1_loss(pred, tgt) + F.binary_cross_entropy_with_logits(cls, torch.zeros_like(cls))


def sigmoid_focal_loss(logits, targets, alpha=0.25, gamma=2.0):
    p = torch.sigmoid(logits)
    ce_ = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = p * targets + (1 - p) * (1 - targets)
    return (ce_ * (1 - pt) ** gamma * (alpha * targets + (1 - alpha) * (1 - targets))).sum() / targets.sum().clamp_min(1)


class RetinaFPN(nn.Module):
    def __init__(self, nc=5, a=3):
        super().__init__()
        self.c2, self.c3, self.c4 = cbr(3, 32, 3, 4), cbr(32, 64, 3, 2), cbr(64, 128, 3, 2)
        self.l2, self.l3, self.l4 = nn.Conv2d(32, 64, 1), nn.Conv2d(64, 64, 1), nn.Conv2d(128, 64, 1)
        self.smooth = nn.ModuleList([nn.Conv2d(64, 64, 3, padding=1) for _ in range(3)])
        self.cls = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, a * nc, 3, padding=1))
        self.box = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, a * 4, 3, padding=1))
        self.nc = nc

    def forward(self, x):
        c2 = self.c2(x)
        c3 = self.c3(c2)
        c4 = self.c4(c3)
        p4 = self.l4(c4)
        p3 = self.l3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")
        p2 = self.l2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="nearest")
        cls, box = [], []
        for p, s in zip((p2, p3, p4), self.smooth):
            p = s(p)
            cls.append(self.cls(p).flatten(2))
            box.append(self.box(p).flatten(2))
        return torch.cat(cls, 2), torch.cat(box, 2)


def retina_loss(out, x):
    cls, box = out
    t = torch.zeros_like(cls)
    t[:, 0, ::7] = 1.0
    return sigmoid_focal_loss(cls, t) + F.smooth_l1_loss(box, torch.zeros_like(box))


class CenterNetish(nn.Module):
    def __init__(self, nc=4):
        super().__init__()
        self.enc = nn.Sequential(cbr(3, 32, 3, 2), cbr(32, 64, 3, 2), cbr(64, 128, 3, 2))
        ups, c = [], 128
        for o in (64, 32):
            ups += [nn.ConvTranspose2d(c, o, 4, 2, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU()]
            c = o
        self.up = nn.Sequential(*ups)
        self.hm, self.wh = nn.Conv2d(c, nc, 1), nn.Conv2d(c, 2, 1)

    def forward(self, x):
        f = self.up(self.enc(x))
        return self.hm(f), self.wh(f)


def centernet_loss(out, x):
    hm, wh = out
    p = torch.sigmoid(hm).clamp(1e-4, 1 - 1e-4)
    tgt = torch.zeros_like(p)
    tgt[:, :, ::5, ::5] = 1.0
    pos = (tgt == 1).float()
    fl = -(pos * (1 - p) ** 2 * p.log() + (1 - pos) * (1 - tgt) ** 4 * p ** 2 * (1 - p).log()).sum() / pos.sum().clamp_min(1)
    return fl + F.l1_loss(wh, torch.zeros_like(wh))


class MixFFN(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.fc1, self.dw, self.fc2 = nn.Linear(c, 4 * c), nn.Conv2d(4 * c, 4 * c, 3, 1, 1, groups=4 * c), nn.Linear(4 * c, c)

    def forward(self, x, H, W):
        x = self.fc1(x)
        B, N, C = x.shape
        x = self.dw(x.transpose(1, 2).reshape(B, C, H, W)).flatten(2).transpose(1, 2)
        return self.fc2(F.gelu(x))


class SegFormerBlock(nn.Module):
    def __init__(self, c, heads, sr):
        super().__init__()
        self.n1, self.n2, self.attn, self.ffn = nn.LayerNorm(c), nn.LayerNorm(c), SRAttention(c, heads, sr), MixFFN(c)

    def forward(self, x, H, W):
        x = x + self.attn(self.n1(x), H, W)
        return x + self.ffn(self.n2(x), H, W)


class SegFormerish(nn.Module):
    def __init__(self, classes=5):
        super().__init__()
        dims = (32, 64)
        self.pe = nn.ModuleList([nn.Conv2d(3, 32, 7, 4, 3), nn.Conv2d(32, 64, 3, 2, 1)])
        self.blocks = nn.ModuleList([SegFormerBlock(32, 1, 4), SegFormerBlock(64, 2, 2)])
        self.norms = nn.ModuleList([nn.LayerNorm(d) for d in dims])
        self.dec = nn.ModuleList([nn.Linear(d, 48) for d in dims])
        self.fuse = nn.Sequential(nn.Conv2d(96, 48, 1, bias=False), nn.BatchNorm2d(48), nn.ReLU())
        self.cls = nn.Conv2d(48, classes, 1)

    def forward(self, img):
        x, feats = img, []
        for pe, blk, nm, dec in zip(self.pe, self.blocks, self.norms, self.dec):
            x = pe(x)
            B, C, H, W = x.shape
            t = nm(blk(x.flatten(2).transpose(1, 2), H, W))
            feats.append(dec(t).transpose(1, 2).reshape(B, 48, H, W))
            x = t.transpose(1, 2).reshape(B, C, H, W)
        size = feats[0].shape[-2:]
        f = torch.cat([F.interpolate(t, size=size, mode="bilinear", align_corners=False) for t in feats], 1)
        return F.interpolate(self.cls(self.fuse(f)), scale_factor=4, mode="bilinear", align_corners=False)


class UNetPlusPlus(nn.Module):
    """Nested dense skip pathways over three levels (X00 X10 X20, X01 X11, X02)."""

    def __init__(self, c=16, classes=3):
        super().__init__()
        blk = lambda i, o: nn.Sequential(cbr(i, o), cbr(o, o))  # noqa: E731
        self.x00, self.x10, self.x20 = blk(3, c), blk(c, 2 * c), blk(2 * c, 4 * c)
        self.x01, self.x11, self.x02 = blk(c + 2 * c, c), blk(2 * c + 4 * c, 2 * c), blk(c + c + 2 * c, c)
        self.pool = nn.MaxPool2d(2)
        self.out = nn.Conv2d(c, classes, 1)

    def forward(self, x):
        up = lambda t: F.interpolate(t, scale_factor=2, mode="bilinear", align_corners=False)  # noqa: E731
        x00 = self.x00(x)
        x10 = self.x10(self.pool(x00))
        x20 = self.x20(self.pool(x10))
        x01 = self.x01(torch.cat([x00, up(x10)], 1))
        x11 = self.x11(torch.cat([x10, up(x20)], 1))
        x02 = self.x02(torch.cat([x00, x01, up(x11)], 1))
        return self.out(x02)


# ----------------------------------------------------------------------------------------------------------
def cases():
    rn, ri, _ = zc.make_rng(3)
    ce = zc.ce
    img = lambda n=16, s=64: (rn(n, 3, s, s), ri(10, n))  # noqa: E731
    C = {}
    C["densenet"] = (lambda: DenseNetish(), lambda: img(), ce)
    C["inception"] = (lambda: Inceptionish(), lambda: img(), ce)
    C["shufflenet"] = (lambda: ShuffleNetish(), lambda: img(), ce)
    C["ghostnet"] = (lambda: GhostNetish(), lambda: img(), ce)
    C["repvgg_train"] = (lambda: RepVGGish(), lambda: img(), ce)
    C["mobilenetv3"] = (lambda: MobileNetV3ish(), lambda: img(), ce)
    C["xception"] = (lambda: Xceptionish(), lambda: img(), ce)
    C["squeezenet"] = (lambda: SqueezeNetish(), lambda: img(), ce)
    C["hrnet"] = (lambda: HRNetish(), lambda: img(), ce)
    C["poolformer"] = (lambda: PoolFormerish(), lambda: img(), ce)
    C["pvt_sra"] = (lambda: PVTish(), lambda: img(), ce)
    C["cait"] = (lambda: CaiTish(), lambda: img(), ce)
    C["convmixer"] = (lambda: ConvMixerish(), lambda: img(), ce)
    C["yolo_c2f_dfl"] = (lambda: YOLOish(), lambda: (rn(8, 3, 96, 96),), yolo_loss)
    C["retina_focal"] = (lambda: RetinaFPN(), lambda: (rn(8, 3, 96, 96),), retina_loss)
    C["centernet"] = (lambda: CenterNetish(), lambda: (rn(8, 3, 96, 96),), centernet_loss)
    C["segformer"] = (lambda: SegFormerish(), lambda: (rn(8, 3, 64, 64), ri(5, 8, 64, 64)),
                      lambda o, x, y: F.cross_entropy(o, y))
    C["unetpp"] = (lambda: UNetPlusPlus(), lambda: (rn(4, 3, 64, 64), ri(3, 4, 64, 64)),
                   lambda o, x, y: F.cross_entropy(o, y))
    return C


N_IN = {name: 1 for name in ("densenet", "inception", "shufflenet", "ghostnet", "repvgg_train", "mobilenetv3",
                              "xception", "squeezenet", "hrnet", "poolformer", "pvt_sra", "cait", "convmixer",
                              "yolo_c2f_dfl", "retina_focal", "centernet", "segformer", "unetpp")}

if __name__ == "__main__":
    zc.main(cases, N_IN, __doc__)
