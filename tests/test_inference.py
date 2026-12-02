"""optimize_for_inference(): BatchNorm folding and ReLU fusion must never change what a model computes, including
on inputs other than the traced example, and must fire where they are safe."""
import copy
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

import rk3588_torch as rt
from rk3588_torch import inference, ops
from rk3588_torch.mode import _FusedReLU

if not rt.npu_available():
    print("SKIP: no NPU")
    sys.exit(0)

torch.manual_seed(0)
ops.MIN_MACS = 0
failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    if not ok or "-v" in sys.argv:
        print(f"{'PASS' if ok else 'FAIL'}  {name} {detail}", flush=True)


def rel(a, b):
    return ((a.double() - b.double()).norm() / (b.double().norm() + 1e-30)).item()


def randomize(m):
    """Non-trivial BatchNorm statistics (a fresh BatchNorm is close to the identity)."""
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, nn.modules.batchnorm._BatchNorm):
                mod.running_mean.normal_(0, 0.5)
                mod.running_var.uniform_(0.3, 2.0)
                mod.weight.uniform_(0.5, 1.5)
                mod.bias.normal_(0, 0.3)
    return m.eval()


class Block(nn.Module):
    """torchvision's BasicBlock: one ReLU module used twice, a downsample branch, an in-place residual add."""

    def __init__(self, i, o, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(i, o, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(o)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(o, o, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(o)
        self.down = None
        if stride != 1 or i != o:
            self.down = nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        idt = x if self.down is None else self.down(x)
        y = self.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        y += idt
        return self.relu(y)


class ResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(3, 2, 1)
        self.body = nn.Sequential(Block(64, 64), Block(64, 128, 2), Block(128, 128))
        self.fc = nn.Linear(128, 100)

    def forward(self, x):
        x = self.pool(self.relu(self.bn(self.stem(x))))
        return self.fc(self.body(x).mean((2, 3)))


class MobileUNet(nn.Module):
    """Depthwise-separable encoder with ReLU6, transposed-convolution decoder (one grouped), skip connection."""

    def __init__(self):
        super().__init__()
        def cbr(i, o, k, s=1, g=1, act=nn.ReLU6):
            return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, groups=g, bias=False), nn.BatchNorm2d(o), act())
        self.a = cbr(3, 32, 3, act=nn.ReLU)
        self.b = nn.Sequential(cbr(32, 32, 3, 2, 32), cbr(32, 64, 1))
        self.up = nn.ConvTranspose2d(64, 32, 4, 2, 1)
        self.upbn = nn.BatchNorm2d(32)
        self.up2 = nn.ConvTranspose2d(32, 64, 3, 1, 1, groups=4, bias=False)
        self.up2bn = nn.BatchNorm2d(64)
        self.head = nn.Conv2d(64, 5, 1)

    def forward(self, x):
        a = self.a(x)
        y = F.relu(self.upbn(self.up(self.b(a)))) + a
        return {"out": self.head(F.relu(self.up2bn(self.up2(y))))}


class Tricky(nn.Module):
    """Everything here must be left alone except `ok`."""

    def __init__(self):
        super().__init__()
        self.twice_read = nn.Conv2d(8, 8, 3, 1, 1)      # its raw output is also used by the residual
        self.bn_a = nn.BatchNorm2d(8)
        self.shared = nn.Conv2d(8, 8, 3, 1, 1)          # used once with and once without its BatchNorm
        self.bn_b = nn.BatchNorm2d(8)
        self.relu_read = nn.Conv2d(8, 8, 3, 1, 1)       # output read by a ReLU and by an add: no fusion
        self.tied1 = nn.Conv2d(8, 8, 1, bias=False)
        self.tied2 = nn.Conv2d(8, 8, 1, bias=False)
        self.tied2.weight = self.tied1.weight
        self.bn_c = nn.BatchNorm2d(8)
        self.ok = nn.Conv2d(8, 8, 3, 1, 1)
        self.bn_ok = nn.BatchNorm2d(8)

    def forward(self, x):
        r = self.twice_read(x)
        x = self.bn_a(r) + r
        x = self.bn_b(self.shared(x)) + self.shared(x)
        z = self.relu_read(x)
        x = F.relu(z) + z
        x = self.bn_c(self.tied1(x)) + self.tied2(x)
        return F.relu(self.bn_ok(self.ok(x)))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(64, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Linear(256, 256))
        self.fc = nn.Linear(256, 64)
        self.bn = nn.BatchNorm1d(64)

    def forward(self, x):
        return torch.relu(self.bn(self.fc(self.net(x))))


class Linear3D(nn.Module):
    """BatchNorm1d on a (B, C, L) linear output normalizes dim 1, not the linear layer's features."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, 16), nn.BatchNorm1d(16))

    def forward(self, x):
        return self.net(x)


class OneD(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv1d(8, 32, 5, padding=2)
        self.b1 = nn.BatchNorm1d(32)
        self.c2 = nn.Conv1d(32, 16, 3)
        self.b2 = nn.BatchNorm1d(16)
        self.c3 = nn.Conv3d(2, 8, 3, padding=1)
        self.b3 = nn.BatchNorm3d(8)

    def forward(self, x, v):
        return F.relu(self.b2(self.c2(F.relu(self.b1(self.c1(x)))))).sum() + F.relu(self.b3(self.c3(v))).mean()


def n_bn(m):
    return sum(isinstance(x, nn.modules.batchnorm._BatchNorm) for x in m.modules())


def run(m, inputs, npu):
    with torch.no_grad():
        if npu:
            with rt.npu_mode():
                out = m(*inputs)
        else:
            out = m(*inputs)
    return out["out"] if isinstance(out, dict) else out


def case(name, model, make_inputs, folded, fused_outside=None, left_bn=None):
    model = randomize(model)
    before = copy.deepcopy(model.state_dict())
    example = make_inputs(0)
    fast = rt.optimize_for_inference(model, example)
    rep = fast._rk_inference
    check(f"{name}: verified", rep["verified"] is True)
    check(f"{name}: folded {folded}", len(rep["folded_bn"]) == folded, str(rep["folded_bn"]))
    if fused_outside is not None:
        check(f"{name}: fused ReLUs", len(rep["fused_relu"]) == fused_outside, str(rep["fused_relu"]))
    if left_bn is not None:
        check(f"{name}: BatchNorms left", n_bn(fast) == left_bn, str(n_bn(fast)))
    check(f"{name}: original untouched", all(torch.equal(before[k], v) for k, v in model.state_dict().items()))
    worst = 0.0
    for seed in (0, 1, 2):                              # including inputs the trace never saw
        inputs = make_inputs(seed)
        want = run(model, inputs, False)
        for npu in (False, True):
            worst = max(worst, rel(run(fast, inputs, npu), want))
    check(f"{name}: outputs", worst < 6e-3, f"{worst:.1e}")
    with torch.inference_mode(), rt.npu_mode():
        a = fast(*make_inputs(1))
    a = a["out"] if isinstance(a, dict) else a
    check(f"{name}: inference_mode", rel(a, run(model, make_inputs(1), False)) < 6e-3)
    # without an example: only Sequential neighbours, and still the same outputs
    plain = rt.optimize_for_inference(model)
    inputs = make_inputs(2)
    e = rel(run(plain, inputs, True), run(model, inputs, False))
    check(f"{name}: without example", e < 6e-3, f"{e:.1e}")
    print(f"ok    {name:<12} folded {len(rep['folded_bn'])} BN, fused {len(rep['fused_relu'])} ReLU outside "
          f"Sequential, worst output rel {worst:.1e}", flush=True)
    return fast


def gen(*shapes):
    def make(seed):
        g = torch.Generator().manual_seed(seed + 10)
        return tuple(torch.randn(s, generator=g) for s in shapes)
    return make


fast = case("resnet", ResNet(), gen((2, 3, 96, 96)), folded=1 + 2 * 3 + 1, left_bn=0)
# stem + each block's conv1 end in a ReLU only; conv2's output goes into the residual add
check("resnet: stem and conv1 ReLUs fused", set(fast._rk_inference["fused_relu"]) >=
      {"stem", "body.0.conv1", "body.1.conv1", "body.2.conv1"}, str(fast._rk_inference["fused_relu"]))
check("resnet: conv2 not fused", not any(n.endswith("conv2") for n in fast._rk_inference["fused_relu"]))
case("mobile-unet", MobileUNet(), gen((1, 3, 48, 48)), folded=5, left_bn=0)
fast = case("tricky", Tricky(), gen((2, 8, 20, 20)), folded=1, left_bn=3)
check("tricky: only `ok` folded", [p[0] for p in fast._rk_inference["folded_bn"]] == ["ok"])
check("tricky: only `ok` fused", fast._rk_inference["fused_relu"] == ["ok"], str(fast._rk_inference["fused_relu"]))
case("mlp", MLP(), gen((128, 64)), folded=2, left_bn=0)
case("linear-3d", Linear3D(), gen((4, 16, 16)), folded=0, left_bn=1)
case("1d-3d", OneD(), gen((4, 8, 100), (2, 2, 6, 20, 20)), folded=3, left_bn=0)

# keyword-argument examples, bf16 models, and a model whose rewrite must be rejected by the verification
m = randomize(ResNet()).to(torch.bfloat16)
x = torch.randn(1, 3, 64, 64).to(torch.bfloat16)
with torch.no_grad():
    want = copy.deepcopy(m).float()(x.float())
fast = rt.optimize_for_inference(m, {"x": x})
check("bf16: dtype kept", all(p.dtype == torch.bfloat16 for p in fast.parameters()))
check("bf16: output", rel(run(fast, (x,), True), want) < 3e-2, f"{rel(run(fast, (x,), True), want):.1e}")


class DataDependent(nn.Module):
    """Reads the layer's weight directly, so folding would change the result: verification must catch it."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 8, 3), nn.BatchNorm2d(8))

    def forward(self, x):
        return self.net(x) + self.net[0].weight.abs().sum() * 0.5


m = randomize(DataDependent())
x = torch.randn(1, 3, 16, 16)
import warnings  # noqa: E402
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    fast = rt.optimize_for_inference(m, x)
check("verification rejects a wrong rewrite", fast._rk_inference["verified"] is False and w and
      not fast._rk_inference["folded_bn"])
with torch.no_grad():
    check("rejected rewrite still correct", rel(fast(x), m(x)) < 6e-3)

# regression: a ResNet block reuses one nn.ReLU for a fused conv output and for the residual sum. The tracer used to
# match the sum by id(), which a later fused output could reuse, turning the shared ReLU into a no-op (output wrong)
class SharedReLUBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c)
        self.conv2, self.bn2 = nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        y = self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(y)) + x)


m = randomize(nn.Sequential(*[SharedReLUBlock(16) for _ in range(10)]))
x = torch.randn(1, 16, 24, 24)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    fast = rt.optimize_for_inference(m, x)
check("shared-ReLU blocks: rewrite verified", fast._rk_inference["verified"] is True and not w)
check("shared-ReLU blocks: BatchNorms folded", len(fast._rk_inference["folded_bn"]) == 20)
with torch.no_grad():
    check("shared-ReLU blocks: output", rel(fast(x), m(x)) < 6e-3)
print("ok    shared-ReLU residual blocks")

# torchvision-sized check of the folding math alone, in fp64
for layer, bn, x in ((nn.Conv2d(6, 12, 3, groups=3), nn.BatchNorm2d(12), torch.randn(2, 6, 9, 9)),
                     (nn.ConvTranspose2d(6, 12, 3, groups=3), nn.BatchNorm2d(12), torch.randn(2, 6, 9, 9)),
                     (nn.ConvTranspose1d(8, 4, 5, stride=3, bias=False), nn.BatchNorm1d(4), torch.randn(2, 8, 30)),
                     (nn.Linear(10, 7), nn.BatchNorm1d(7, affine=False), torch.randn(20, 10))):
    layer, bn = layer.double(), bn.double().eval()
    with torch.no_grad():
        bn.running_mean.normal_()
        bn.running_var.uniform_(0.2, 3)
        if bn.affine:
            bn.weight.normal_()
            bn.bias.normal_()
        want = bn(layer(x.double()))
        check("fold_batch_norm returns True", inference.fold_batch_norm(layer, bn))
        check(f"fold math {type(layer).__name__}", rel(layer(x.double()), want) < 1e-12)
print("ok    fold math, bf16, verification fallback")

print("ALL PASS" if not failures else f"FAILURES: {failures}")
sys.exit(1 if failures else 0)
