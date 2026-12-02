"""Interleaved A/B timing of one training step with a feature switched on and off in the same process.

    OMP_NUM_THREADS=3 python3 bench/bench_ab.py rk3588_torch.tensorops.ENABLED [mlp resnet18 gpt unet] [--rounds N]

The flag is a dotted path to a module-level boolean. Each round times 4 steps with the flag on, then 4 with it off
(alternating the order between rounds), so slow drift (clocks, temperature, page cache) hits both sides equally.
Prints the median and best step time of each side and the ratio.
"""
import importlib
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import rk3588_torch as rk  # noqa: E402

torch.set_num_threads(3)
args = [a for a in sys.argv[1:] if not a.startswith("--")]
rounds = int(sys.argv[sys.argv.index("--rounds") + 1]) if "--rounds" in sys.argv else 4
if "--rounds" in sys.argv:
    args.remove(sys.argv[sys.argv.index("--rounds") + 1])
modname, attr = args[0].rsplit(".", 1)
mod = importlib.import_module(modname)
src = open(os.path.join(os.path.dirname(__file__), "bench_arch.py")).read()
exec(src[:src.index("def median_ms")])          # the model zoo and CASES of bench_arch.py

for name in (args[1:] or list(CASES)):
    make, batch, loss_fn, _ = CASES[name]
    torch.manual_seed(0)
    model = rk.convert(make()).train()
    opt = rk.optim.AdamW(model.parameters(), lr=1e-4)
    x, y = batch()

    def step():
        opt.zero_grad(set_to_none=True)
        with rk.npu_mode():
            loss_fn(model, x, y).backward()
        opt.step()

    for _ in range(3):
        step()
    times = {True: [], False: []}
    for r in range(rounds):
        for flag in ((True, False) if r % 2 == 0 else (False, True)):
            setattr(mod, attr, flag)
            for _ in range(4):
                s = time.perf_counter()
                step()
                times[flag].append((time.perf_counter() - s) * 1e3)
                time.sleep(0.2)
    setattr(mod, attr, True)
    on, off = statistics.median(times[True]), statistics.median(times[False])
    print(f"{name:<9} on {on:7.1f} ms (best {min(times[True]):6.1f})   off {off:7.1f} ms (best {min(times[False]):6.1f})"
          f"   off/on {off / on:5.3f}x", flush=True)
