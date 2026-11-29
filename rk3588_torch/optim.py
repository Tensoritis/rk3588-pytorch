"""SGD, Adam and AdamW with the update run by one fused NEON pass on the library's thread pool.

    opt = rk3588_torch.optim.AdamW(model.parameters(), lr=3e-4)       # instead of torch.optim.AdamW
    rk3588_torch.optim.accelerate(opt)                                # or convert an optimizer you already have

They are subclasses of the torch.optim classes: same arguments, same update rules, same state_dict (checkpoints move
freely between the two), and they work with learning-rate schedulers and optimizer hooks. fp32 and bf16 parameters on
the CPU take the fused path; anything it doesn't cover (amsgrad, capturable, differentiable, sparse or complex
gradients, other dtypes) runs PyTorch's own step. RKNPU_OPTIM=0 turns the fused path off.
"""
import ctypes
import inspect
import math
import os

import torch

ENABLED = os.environ.get("RKNPU_OPTIM", "1") != "0"
_SGD, _ADAM, _ADAMW = 0, 1, 2
_DTYPES = (torch.float32, torch.bfloat16)


def _lib():
    from ._lib import default_npu
    return default_npu()


def _available():
    if not ENABLED:
        return False
    from ._lib import npu_available
    return npu_available()


def _dense_layout(t):
    if t.is_contiguous():
        return torch.contiguous_format
    if t.dim() == 4 and t.is_contiguous(memory_format=torch.channels_last):
        return torch.channels_last
    if t.dim() == 5 and t.is_contiguous(memory_format=torch.channels_last_3d):
        return torch.channels_last_3d
    return None


def _param_ok(p, g):
    # (this runs for every parameter on every step, so the common contiguous case asks as little as possible)
    dtype = p.dtype
    return (dtype in _DTYPES and g.dtype == dtype and g.layout == torch.strided and p.layout == torch.strided
            and p.is_cpu and g.shape == p.shape and (p.is_contiguous() or _dense_layout(p) is not None)
            and not g.is_neg())


def _like(t, p):
    """t with p's memory layout (the kernel walks both as flat arrays)."""
    if (t.is_contiguous() and p.is_contiguous()) or t.stride() == p.stride():
        return t
    return torch.empty_like(p, memory_format=torch.preserve_format).copy_(t)


class _Batch:
    """The per-tensor arguments of one fused kernel call (one param group)."""

    def __init__(self):
        self.p, self.g, self.s1, self.s2, self.n, self.bf, self.first, self.step_size, self.bc2 = \
            [], [], [], [], [], [], [], [], []
        self.keep = []                       # temporaries that must outlive the call

    def add(self, p, g, s1=None, s2=None, first=False, step_size=0.0, bc2=1.0):
        self.keep.append((g, s1, s2))
        self.p.append(p.data_ptr())
        self.g.append(g.data_ptr())
        self.s1.append(s1.data_ptr() if s1 is not None else None)
        self.s2.append(s2.data_ptr() if s2 is not None else None)
        self.n.append(p.numel())
        self.bf.append(p.dtype == torch.bfloat16)
        self.first.append(first)
        self.step_size.append(step_size)
        self.bc2.append(bc2)

    def run(self, kind, params, hp, nesterov=False, maximize=False):
        n = len(self.p)
        if not n:
            return
        vp = ctypes.c_void_p * n
        _lib().optim_step(kind, n, vp(*self.p), vp(*self.g), vp(*self.s1), vp(*self.s2), (ctypes.c_long * n)(*self.n),
                          (ctypes.c_uint8 * n)(*self.bf), (ctypes.c_uint8 * n)(*self.first),
                          (ctypes.c_float * n)(*self.step_size), (ctypes.c_float * n)(*self.bc2),
                          (ctypes.c_double * 7)(*hp), nesterov, maximize)
        _bump(params)


def _bump(params):
    """The kernel writes through raw pointers: bump the version counters so autograd (and the packed-weight cache)
    see that the parameters changed."""
    inc = getattr(torch.autograd.graph, "increment_version", None)
    if inc is not None:
        live = [p for p in params if not p.is_inference()]
        if live:
            inc(live)


class _Fused:
    """Mixin: step() through the fused kernel when every parameter group qualifies, else PyTorch's step."""

    _torch_class = None

    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if not (_available() and self._fused_ok()):
            self._torch_step()
            return loss
        with torch.no_grad():
            for group in self.param_groups:
                self._fused_group(group)
        return loss

    def _torch_step(self):
        # the undecorated parent step: calling the decorated one would run the step hooks a second time
        raw = inspect.unwrap(self._torch_class.step)
        with torch.set_grad_enabled(bool(self.defaults.get("differentiable", False))):
            raw(self)

    def _fused_ok(self):
        for group in self.param_groups:
            if group.get("differentiable") or group.get("amsgrad") or group.get("capturable"):
                return False
            for p in group["params"]:
                g = p.grad
                if g is not None and not _param_ok(p, g):
                    return False
        return True


class SGD(_Fused, torch.optim.SGD):
    _torch_class = torch.optim.SGD

    def _fused_group(self, group):
        momentum = float(group["momentum"])
        batch, touched = _Batch(), []
        for p in group["params"]:
            if p.grad is None:
                continue
            g = _like(p.grad, p)
            buf, first = None, False
            if momentum != 0:
                state = self.state[p]
                buf = state.get("momentum_buffer")
                if buf is None:
                    buf = torch.empty_like(p, memory_format=torch.preserve_format)
                    first = True
                else:
                    buf = state["momentum_buffer"] = _like(buf.to(p.dtype), p)
                state["momentum_buffer"] = buf
            batch.add(p, g, buf, first=first)
            touched.append(p)
        hp = (float(group["lr"]), momentum, float(group["dampening"]), float(group["weight_decay"]), 0.0, 0.0, 0.0)
        batch.run(_SGD, touched, hp, bool(group["nesterov"]), bool(group["maximize"]))


class _AdamFused(_Fused):
    _decoupled_default = False

    def _fused_group(self, group):
        lr = float(group["lr"])
        b1, b2 = (float(b) for b in group["betas"])
        batch, touched, steps, moments = _Batch(), [], [], []
        for p in group["params"]:
            grad = p.grad
            if grad is None:
                continue
            g = _like(grad, p)
            state = self.state[p]
            if len(state) == 0:
                state["step"] = torch.tensor(0.0, dtype=torch.float32)
                state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            m, v = state["exp_avg"], state["exp_avg_sq"]
            dtype, contiguous = p.dtype, p.is_contiguous()
            if m.dtype != dtype or not (contiguous and m.is_contiguous()):      # a loaded checkpoint may differ
                if m.dtype != dtype or m.stride() != p.stride():                # in dtype or memory layout
                    m = state["exp_avg"] = torch.empty_like(p, memory_format=torch.preserve_format).copy_(m)
            if v.dtype != dtype or not (contiguous and v.is_contiguous()):
                if v.dtype != dtype or v.stride() != p.stride():
                    v = state["exp_avg_sq"] = torch.empty_like(p, memory_format=torch.preserve_format).copy_(v)
            step = state["step"]
            if not torch.is_tensor(step):
                step = state["step"] = torch.tensor(float(step), dtype=torch.float32)
            steps.append(step)
            moments.append((g, m, v))
            touched.append(p)
        if not touched:
            return
        torch._foreach_add_(steps, 1.0)                        # one call instead of one per parameter
        counts = torch.stack(steps).tolist()
        cache = {}
        for p, (g, m, v), t in zip(touched, moments, counts):
            sizes = cache.get(t)
            if sizes is None:
                sizes = cache[t] = (lr / (1.0 - b1 ** t), math.sqrt(1.0 - b2 ** t))
            batch.add(p, g, m, v, step_size=sizes[0], bc2=sizes[1])
        decoupled = group.get("decoupled_weight_decay", self._decoupled_default)
        hp = (lr, 0.0, 0.0, float(group["weight_decay"]), b1, b2, float(group["eps"]))
        batch.run(_ADAMW if decoupled else _ADAM, touched, hp, False, bool(group["maximize"]))


class Adam(_AdamFused, torch.optim.Adam):
    _torch_class = torch.optim.Adam


class AdamW(_AdamFused, torch.optim.AdamW):
    _torch_class = torch.optim.AdamW
    _decoupled_default = True


_CLASSES = {torch.optim.SGD: SGD, torch.optim.Adam: Adam, torch.optim.AdamW: AdamW}


def accelerate(optimizer):
    """Switch an existing torch.optim.SGD / Adam / AdamW to the fused step, in place (state and param groups are
    kept). Call it before creating a learning-rate scheduler for the optimizer. Returns the optimizer."""
    cls = _CLASSES.get(type(optimizer))
    if cls is None:
        if isinstance(optimizer, _Fused):
            return optimizer
        raise TypeError(f"no fused version of {type(optimizer).__name__} (SGD, Adam and AdamW have one)")
    if "step" in optimizer.__dict__:
        raise RuntimeError("this optimizer's step() has already been wrapped (by a learning-rate scheduler?); "
                           "call accelerate() before creating the scheduler")
    optimizer.__class__ = cls
    patch = getattr(optimizer, "_patch_step_function", None)
    if patch is not None:
        patch()                              # PyTorch's step hooks / profiler wrapper for the new class
    return optimizer
