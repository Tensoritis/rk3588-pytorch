"""Forked children (DataLoader workers, multiprocessing with the default 'fork' start method) after the parent
has used the NPU and the CPU kernels: the child must neither hang nor disturb the parent.

    python3 tests/test_fork.py
"""
import multiprocessing as mp
import os
import sys
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import rk3588_torch as rt  # noqa: E402
from rk3588_torch import ops  # noqa: E402

warnings.filterwarnings("ignore", category=DeprecationWarning)
if not rt.npu_available():
    print("SKIP: no NPU")
    sys.exit(0)

torch.set_num_threads(1)       # PyTorch's own OpenMP pool is not fork-safe either; keep it out of this test
ops.MIN_MACS = 100_000
torch.manual_seed(0)
X, W = torch.randn(2, 1024), torch.randn(2048, 1024)
A, B = torch.randn(300, 400), torch.randn(400, 500)
N = torch.randn(64, 4096)


def work():
    """One call each of: the thread-pool CPU matmul, a norm kernel, and a weight-cached NPU linear."""
    with torch.no_grad(), rt.npu_mode(calibrate=False):
        small = F.linear(X, W)                          # NEON kernel on the pool
        norm = F.layer_norm(N, (4096,))                 # norm kernel on the pool
        big = F.linear(A, B.t())                        # NPU, weight cached
    return small, norm, big


def child(q):
    try:
        got = work()
        q.put([g.numpy() for g in got])
    except Exception as e:  # noqa: BLE001
        q.put(repr(e))


def close(a, b):
    return ((a - b).norm() / b.norm()).item() < 1e-2


want = (X @ W.t(), F.layer_norm(N, (4096,)), A @ B)
fails = 0
for _ in range(2):
    work()                                              # parent: pool started, buffers and weight cache filled
ctx = mp.get_context("fork")
for rnd in range(3):
    q = ctx.Queue()
    procs = [ctx.Process(target=child, args=(q,)) for _ in range(2)]
    for p in procs:
        p.start()
    mine = [work() for _ in range(5)]                   # parent keeps working while the children run
    try:
        results = [q.get(timeout=60) for _ in procs]
    except Exception:  # noqa: BLE001
        print(f"FAIL  round {rnd}: a forked child hung")
        for p in procs:
            p.kill()
        sys.exit(1)
    for p in procs:
        p.join(30)
    for r in results:
        ok = not isinstance(r, str) and all(close(torch.from_numpy(g), w) for g, w in zip(r, want))
        fails += not ok
        if not ok:
            print(f"FAIL  round {rnd} child: {r if isinstance(r, str) else 'wrong result'}")
    ok = all(close(g, w) for m in mine for g, w in zip(m, want))
    fails += not ok
    if not ok:
        print(f"FAIL  round {rnd}: parent results changed")


class DS(torch.utils.data.Dataset):
    def __len__(self):
        return 8

    def __getitem__(self, i):
        return work()[0] * 0 + i


rt.enable(calibrate=False)
seen = [b[:, 0, 0].tolist() for b in torch.utils.data.DataLoader(DS(), batch_size=4, num_workers=2, timeout=60)]
rt.disable()
ok = seen == [[0, 1, 2, 3], [4, 5, 6, 7]]
fails += not ok
if not ok:
    print("FAIL  DataLoader workers:", seen)
ok = all(close(g, w) for g, w in zip(work(), want))
fails += not ok
print("fork test passed" if not fails else f"{fails} failures")
sys.exit(1 if fails else 0)
