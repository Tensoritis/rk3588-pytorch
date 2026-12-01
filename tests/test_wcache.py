"""The C weight cache's bookkeeping and its admission policy.

Regression: dropping an entry subtracted its size after buf_free() had cleared it, so every drop (a weight that
changed, an evicted entry) left its bytes counted for ever and the cache slowly stopped caching."""
import sys

import torch

import rk3588_torch as rt
from rk3588_torch import ops, wcache

if not rt.npu_available():
    print("SKIP: no NPU")
    sys.exit(0)

torch.manual_seed(0)
ops.MIN_MACS = 0
npu = rt.default_npu()
failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'ok   ' if ok else 'FAIL '} {name} {detail}", flush=True)


def call(a, w):
    y = ops.gemm(a, w, cache_b="t")
    ref = a @ w
    assert (y - ref).norm() < 3e-3 * ref.norm(), "wrong result"
    return npu.stats()["cache_hits"]


wcache.clear()
a, w = torch.randn(32, 1024), torch.randn(1024, 1024)
for step in range(60):                      # a weight that changes between pairs of uses
    for _ in range(3):
        call(a, w)
    w.mul_(0.999)
check("one live entry after 60 versions", npu.wcache_info()["entries"] <= 1 and npu.wcache_info()["bytes"] <= 3 << 20,
      str(npu.wcache_info()))
wcache.clear()
check("clear() returns the count to zero", npu.wcache_info() == {"bytes": 0, "entries": 0}, str(npu.wcache_info()))

# a loop over more weights than fit keeps a stable subset (plain LRU would never hit)
npu.set_wcache_mb(48)
ws = [torch.randn(1024, 2048) for _ in range(12)]       # ~4 MB packed each
ws += [torch.randn(1024, 2048) for _ in range(6)]       # 18 x 4 MB = 72 MB over a 48 MB cap
a = torch.randn(32, 1024)
for p in range(5):
    hits = sum(call(a, w_) for w_ in ws)
check("cyclic working set 1.5x the cap: stable subset hits", hits >= 8, f"{hits}/18 hits on the last pass")
check("stays under the cap", npu.wcache_info()["bytes"] <= (48 << 20) + (1 << 16), str(npu.wcache_info()))
# the working set changes completely: the newcomers replace the stale entries
new = [torch.randn(1024, 2048) for _ in range(6)]
for p in range(5):
    hits = sum(call(a, w_) for w_ in new)
check("a new working set takes over", hits == 6, f"{hits}/6")
wcache.clear()
npu.set_wcache_mb(256)
check("empty again", npu.wcache_info() == {"bytes": 0, "entries": 0})

print("ALL PASS" if not failures else f"FAILURES: {failures}")
sys.exit(1 if failures else 0)
