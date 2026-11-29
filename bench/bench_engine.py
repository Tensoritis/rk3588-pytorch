"""A/B for the engine changes: run once with PYTHONPATH=base and once with PYTHONPATH=work."""
import time, statistics, torch, torch.nn.functional as F, rk3588_torch as rk
from rk3588_torch import ops, wcache
torch.set_num_threads(3); torch.manual_seed(0)
ops.VERIFY = "off"; ops.MIN_MACS = 0
npu = rk.default_npu()
def t(fn, reps=9):
    fn(); fn()
    v = []
    for _ in range(reps):
        s = time.perf_counter(); fn(); v.append((time.perf_counter() - s) * 1e3)
        time.sleep(0.03)
    return statistics.median(v)
print("GEMM ms (train-like: weight not cached)")
for M, K, N in ((32,1024,4096),(32,4096,4096),(32,4096,1024),(128,1024,4096),(128,4096,4096),(64,1024,1024),(128,768,768),(1,4096,4096),(256,2048,2048),(512,768,3072)):
    for dt in (torch.float32, torch.bfloat16):
        a, b = torch.randn(M,K).to(dt), torch.randn(K,N).to(dt)
        print(f"  {M}x{K}x{N} {str(dt)[6:]}: {t(lambda: ops.gemm(a,b)):8.2f}  tasks {npu.stats()['tasks']}", flush=True)
print("GEMM ms (inference: cached weight)")
for M, K, N in ((1,2048,2048),(1,1536,8960),(8,1024,4096),(32,1024,4096),(32,4096,4096),(128,768,768)):
    a, b = torch.randn(M,K), torch.randn(K,N)
    for _ in range(3): ops.gemm(a,b,cache_b="bench")
    ms = t(lambda: ops.gemm(a,b,cache_b="bench"))
    st = npu.stats()
    print(f"  {M}x{K}x{N}: {ms:8.2f}  tasks {st['tasks']} hit {st['cache_hits']}", flush=True)
    wcache.clear()
print("cached weight with varying M (64 first, then 17): packed copy reused?")
a64, a17, w = torch.randn(64,1536), torch.randn(17,1536), torch.randn(1536,1536)
for _ in range(3): ops.gemm(a64,w,cache_b="v")
h = []
for a in (a17, torch.randn(1,1536), torch.randn(700,1536), a64):
    ops.gemm(a,w,cache_b="v"); h.append(npu.stats()['cache_hits'])
print("  hits for M=17,1,700,64:", h)
wcache.clear()
import sys
if "--no-stem" in sys.argv: CONVS_SKIP = 3
else: CONVS_SKIP = None
print("conv ms")
for N,C,H,O,k,s in ((1,3,224,64,7,2),(1,64,56,64,3,1),(1,64,112,64,3,1),(1,128,28,128,3,1),(1,256,14,256,3,1),(1,512,7,512,3,1),(1,256,56,256,3,1),(8,64,56,64,3,1),(1,64,224,64,3,1)):
    if C == CONVS_SKIP: continue
    for dt in (torch.float32, torch.bfloat16):
        x, w = torch.randn(N,C,H,H).to(dt), (torch.randn(O,C,k,k)*0.05).to(dt)
        ops.set_enabled(True)          # a rejected shape must not leave the NPU disabled for the later ones
        before = ops.stats()['fallbacks']
        ms = t(lambda: ops.conv(x,w,s,k//2))
        print(f"  {N}x{C}x{H}x{H}->{O} k{k} {str(dt)[6:]}: {ms:8.2f}  {'on NPU' if ops.stats()['fallbacks'] == before else 'FELL BACK TO CPU'}", flush=True)
print("cyclic weights over the cache cap (cap 96 MB, 12 weights of 16 MB packed, 6 passes)")
ops.set_enabled(True); npu.set_wcache_mb(96); wcache.clear()
ws = [torch.randn(2048,4096) for _ in range(12)]
a = torch.randn(32,2048)
for p in range(6):
    s = time.perf_counter(); hits = 0
    for w_ in ws:
        ops.gemm(a, w_, cache_b="cyc"); hits += npu.stats()['cache_hits']
    i = wcache.info()
    print(f"  pass {p}: {1e3*(time.perf_counter()-s):7.1f} ms, hits {hits}/12  entries py {i['entries']} npu {i['npu_entries']} "
          f"{i['npu_bytes'] >> 20} MB, tasks {npu.stats()['tasks']}, cpu fallbacks {ops.stats()['fallbacks']}", flush=True)
