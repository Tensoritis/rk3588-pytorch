"""Runner shared by the model-zoo tests that follow tests/test_zoo.py (test_zoo3_vision.py, test_zoo4_seq.py,
test_zoo5_misc.py): one training step per architecture, CPU fp32 vs convert() + npu_mode() with identical weights,
gradient error against the precision's own rounding bound, speedup, share of MACs on the NPU, fallbacks.

    python3 tests/test_zoo3_vision.py [--only a,b] [--skip c] [--precision fp16|bf16] [--reps 2] [--threads 3]
    python3 tests/test_zoo3_vision.py --fake        # no NPU: checks routing and autograd plumbing only
"""
import argparse
import gc
import os
import sys
import traceback

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import test_zoo as z  # noqa: E402

TOL = {"fp16": 2e-2, "bf16": 6e-2, "fp16_out16": 2e-2, "fp16x3": 1e-3, "int8": 0.25}


def ce(o, *rest):
    return F.cross_entropy(o, rest[-1])


def make_rng(seed):
    g = torch.Generator().manual_seed(seed)
    rn = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    ri = lambda hi, *s: torch.randint(0, hi, s, generator=g)  # noqa: E731
    ru = lambda *s: torch.rand(*s, generator=g)  # noqa: E731
    return rn, ri, ru


def main(cases, n_in, description=""):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--only", default="")
    ap.add_argument("--skip", default="")
    ap.add_argument("--precision", default="fp16")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.list:
        print("\n".join(cases()))
        return
    if args.fake:
        z.install_fake()
    z.N_IN.update(n_in)
    tol = TOL[args.precision]
    only = [s for s in args.only.split(",") if s]
    skip = [s for s in args.skip.split(",") if s]
    print(f"{'model':<18}{'cpu ms':>9}{'npu ms':>9}{'speedup':>9}{'grad err':>10}{'cpu lowp':>10}{'loss d':>9}"
          f"{'on NPU':>8}{'fallbk':>7}  ok", flush=True)
    bad = 0
    for name, (mk, mkin, lf) in cases().items():
        if (only and name not in only) or name in skip:
            continue
        try:
            r = z.run_case(name, mk, mkin, lf, args.precision, args.reps, tol)
            bad += not r["ok"]
            be = f"{r['base_err']:.1e}" if r["base_err"] is not None else "-"
            print(f"{name:<18}{r['cpu_ms']:>9.1f}{r['npu_ms']:>9.1f}{r['speedup']:>8.2f}x{r['grad_err']:>10.1e}"
                  f"{be:>10}{r['loss_diff']:>9.1e}{r['npu_share'] * 100:>7.0f}%{r['fallbacks']:>7}  "
                  f"{'yes' if r['ok'] else 'NO'}", flush=True)
        except Exception as e:  # noqa: BLE001
            bad += 1
            print(f"{name:<18} ERROR {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
        gc.collect()
    print(f"\n{'all ok' if not bad else f'{bad} problem(s)'}")
    sys.exit(1 if bad else 0)
