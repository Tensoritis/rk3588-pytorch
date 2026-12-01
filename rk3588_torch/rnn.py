"""nn.LSTM / nn.GRU and their cells: input projections on the NPU, the recurrence in a native CPU loop.

PyTorch's CPU LSTM/GRU is a fused kernel that npu_mode() can't look into, so recurrent models ran entirely on the
CPU. Half or more of an RNN's multiply-adds are the input projections W_ih x_t, which don't depend on the hidden
state: for every layer and direction they are one (T*B x in) @ (in x gates) GEMM (on the NPU when big enough).
The recurrence h_{t-1} W_hh and the gate math run in C on the big cores (rk_rnn_forward / rk_rnn_backward).

npu_mode() uses them for any nn.LSTM / nn.GRU / cell; convert() swaps the modules (same parameters, same
state_dict). They fall back to
PyTorch's own implementation for what they don't cover: PackedSequence inputs, LSTM proj_size, unbatched inputs,
non-CPU tensors, or when the NPU isn't usable.
"""
import os

import torch
import torch.nn.functional as F

from . import fastmm, norm, ops
from ._lib import default_npu


def _usable(x, mod):
    return (isinstance(x, torch.Tensor) and x.dim() == 3 and x.device.type == "cpu"
            and x.dtype in (torch.float32, torch.bfloat16) and ops._enabled and ops.npu_available()
            and getattr(mod, "proj_size", 0) == 0)


# Per-step h @ W_hh: on the NPU when a step has at least REC_MACS multiply-adds (measured crossover ~30M on the
# Rock 5B: B=32,H=512 LSTM 781 vs 924 ms/step on the NPU; B=32,H=512 GRU, 25M, is faster on the CPU).
# RKNPU_RNN_REC_NPU = auto (default) | 1 (always) | 0 (never).
REC_NPU = os.environ.get("RKNPU_RNN_REC_NPU", "auto")
REC_MACS = float(os.environ.get("RKNPU_RNN_REC_MACS", 30e6))


def _rec_on_npu(h, w_t):
    if REC_NPU in ("auto", None):
        return h.shape[0] * w_t.shape[0] * w_t.shape[1] >= REC_MACS
    return REC_NPU in (True, "1")


def _rec_mm(h, w_t, out):
    """h @ w_t for one timestep (small M = batch)."""
    if _rec_on_npu(h, w_t):
        out.copy_(ops.gemm(h, w_t, cache_b="rnn_whh"))
    else:
        torch.mm(h, w_t, out=out)
    return out


# The recurrence itself runs in C (rk_rnn_forward / rk_rnn_backward): a Python loop spends more time in
# PyTorch's per-op overhead and its slow small matmuls than in arithmetic (one clip through a 2-layer
# bidirectional GRU: 270 ms in Python, 225 ms in nn.GRU). RKNPU_RNN_NATIVE=0 selects the Python loop.
NATIVE = os.environ.get("RKNPU_RNN_NATIVE", "1") != "0"
# whether npu_mode() takes over torch.lstm / torch.gru / the cell functions
ROUTE = os.environ.get("RKNPU_RNN", "1") != "0"


def _native_ok(xp, h0, w_hh):
    """Use the C loop: fp32 / bf16 on the CPU, and not a step so large that the NPU should take h @ W_hh."""
    if not NATIVE or torch.jit.is_tracing() or torch.compiler.is_compiling() or norm._transformed(xp):
        return False
    return REC_NPU not in (True, "1") and not (_rec_on_npu(h0, w_hh.t()) and ops._enabled)


def _f32c(t):
    return None if t is None else t.detach().to(torch.float32).contiguous()


def _native_forward(cell, xp, h0, c0, w_hh, b_hh, reverse):
    """Returns (acts, hs, cs, hns, y), all fp32, laid out as the Python loops save them."""
    T, B, G = xp.shape
    H = G // (3 if cell else 4)
    x, w, b = _f32c(xp), _f32c(w_hh), _f32c(b_hh)
    acts, y = torch.empty((T, B, G)), torch.empty((T, B, H))
    hs = torch.empty((T + 1, B, H))
    hs[0] = h0
    cs = hns = None
    if cell:
        hns = torch.empty((T, B, H))
    else:
        cs = torch.empty((T + 1, B, H))
        cs[0] = c0
    default_npu().rnn_forward(cell, T, B, H, x.data_ptr(), w.data_ptr(), b.data_ptr() if b is not None else 0,
                              reverse, acts.data_ptr(), hs.data_ptr(), cs.data_ptr() if cs is not None else 0,
                              hns.data_ptr() if hns is not None else 0, y.data_ptr())
    return acts, hs, cs, hns, y


def _native_backward(cell, acts, hs, cs, hns, w_hh, reverse, dy, dhn, dcn):
    """Returns (dx, dp, dh0, dc0); dp is dx itself for the LSTM."""
    T, B, G = acts.shape
    H = hs.shape[2]
    w = _f32c(w_hh)
    dy = _f32c(dy)
    dh = torch.zeros((B, H)) if dhn is None else dhn.to(torch.float32).contiguous().clone()
    dc = None
    if not cell:
        dc = torch.zeros((B, H)) if dcn is None else dcn.to(torch.float32).contiguous().clone()
    dx = torch.empty((T, B, G))
    dp = torch.empty((T, B, G)) if cell else None
    p = lambda t: t.data_ptr() if t is not None else 0           # noqa: E731
    default_npu().rnn_backward(cell, T, B, H, p(acts), p(hs), p(cs), p(hns), p(w), reverse, p(dy), p(dh), p(dc),
                               p(dx), p(dp))
    return dx, dp if cell else dx, dh, dc


class _LSTMRec(torch.autograd.Function):
    """LSTM recurrence given precomputed input projections xp (T, B, 4H). No per-step autograd graph: the
    backward is a hand-written loop, and dW_hh / db_hh are single GEMMs/reductions over all timesteps."""

    @staticmethod
    def forward(ctx, xp, h0, c0, w_hh, b_hh, reverse):
        with torch._C.DisableTorchFunction():
            ctx.reverse, ctx.has_b, ctx.dtype = reverse, b_hh is not None, xp.dtype
            ctx.native = _native_ok(xp, h0, w_hh)
            if ctx.native:
                gates, hs, cs, _, y = _native_forward(0, xp, h0, c0, w_hh, b_hh, reverse)
                ctx.save_for_backward(gates, hs, cs, w_hh)
                return y.to(xp.dtype), hs[-1].to(xp.dtype, copy=True), cs[-1].to(xp.dtype, copy=True)
            T, B, G = xp.shape
            H = G // 4
            gates = torch.empty_like(xp)                       # activated i, f, g, o
            hs = xp.new_empty(T + 1, B, H)
            cs = xp.new_empty(T + 1, B, H)
            w_t = w_hh.t()
            hp = xp.new_empty(B, G)
            steps = range(T - 1, -1, -1) if reverse else range(T)
            k = 0
            hs[0], cs[0] = h0, c0
            for t in steps:
                _rec_mm(hs[k], w_t, hp)
                g = gates[t]
                torch.add(xp[t], hp, out=g)
                if b_hh is not None:
                    g += b_hh
                torch.sigmoid(g[:, :2 * H], out=g[:, :2 * H])
                torch.tanh(g[:, 2 * H:3 * H], out=g[:, 2 * H:3 * H])
                torch.sigmoid(g[:, 3 * H:], out=g[:, 3 * H:])
                i, f, gg, o = g[:, :H], g[:, H:2 * H], g[:, 2 * H:3 * H], g[:, 3 * H:]
                c = cs[k + 1]
                torch.mul(f, cs[k], out=c)
                c.addcmul_(i, gg)
                torch.mul(o, torch.tanh(c), out=hs[k + 1])
                k += 1
            y = hs[1:].clone() if not reverse else hs[1:].flip(0)
        ctx.save_for_backward(gates, hs, cs, w_hh)
        return y.contiguous(), hs[T].clone(), cs[T].clone()

    @staticmethod
    def backward(ctx, dy, dhn, dcn):
        gates, hs, cs, w_hh = ctx.saved_tensors
        reverse = ctx.reverse
        with torch._C.DisableTorchFunction():
            T, B, G = gates.shape
            H = G // 4
            if ctx.native:
                dG, _, dh, dc = _native_backward(0, gates, hs, cs, None, w_hh, reverse, dy, dhn, dcn)
                hprev = hs[:-1] if not reverse else hs[:-1].flip(0)
                dGf = dG.reshape(T * B, G)
                dW = ops.gemm(dGf.t(), hprev.reshape(T * B, H)).to(w_hh.dtype)
                db = dGf.sum(0).to(w_hh.dtype) if ctx.has_b else None
                dh0 = dh.to(ctx.dtype) if ctx.needs_input_grad[1] else None
                dc0 = dc.to(ctx.dtype) if ctx.needs_input_grad[2] else None
                return dG.to(ctx.dtype), dh0, dc0, dW, db, None
            dG = torch.empty_like(gates)
            dh = dhn.clone() if dhn is not None else gates.new_zeros(B, H)
            dc = dcn.clone() if dcn is not None else gates.new_zeros(B, H)
            steps = list(range(T - 1, -1, -1) if reverse else range(T))
            for k in range(T - 1, -1, -1):
                t = steps[k]
                if dy is not None:
                    dh += dy[t]
                g = gates[t]
                i, f, gg, o = g[:, :H], g[:, H:2 * H], g[:, 2 * H:3 * H], g[:, 3 * H:]
                tc = torch.tanh(cs[k + 1])
                d = dG[t]
                torch.mul(dh, tc, out=d[:, 3 * H:])
                d[:, 3 * H:] *= o * (1 - o)
                dc.addcmul_(dh * o, 1 - tc * tc)
                torch.mul(dc, gg, out=d[:, :H])
                d[:, :H] *= i * (1 - i)
                torch.mul(dc, cs[k], out=d[:, H:2 * H])
                d[:, H:2 * H] *= f * (1 - f)
                torch.mul(dc, i, out=d[:, 2 * H:3 * H])
                d[:, 2 * H:3 * H] *= 1 - gg * gg
                dc.mul_(f)
                torch.mm(d, w_hh, out=dh)
            # h_{t-1} for every gate row, in the same (T, B) order as dG
            hprev = hs[:-1] if not reverse else hs[:-1].flip(0)
            dGf = dG.reshape(T * B, G)
            dW = ops.gemm(dGf.t(), hprev.reshape(T * B, H)).to(w_hh.dtype)    # one NPU GEMM over all steps
            db = dGf.sum(0) if ctx.has_b else None
            dh0 = dh if ctx.needs_input_grad[1] else None
            dc0 = dc if ctx.needs_input_grad[2] else None
        return dG, dh0, dc0, dW, db, None


class _GRURec(torch.autograd.Function):
    """GRU recurrence given xp (T, B, 3H) = x W_ih^T + b_ih."""

    @staticmethod
    def forward(ctx, xp, h0, w_hh, b_hh, reverse):
        with torch._C.DisableTorchFunction():
            ctx.reverse, ctx.has_b, ctx.dtype = reverse, b_hh is not None, xp.dtype
            ctx.native = _native_ok(xp, h0, w_hh)
            if ctx.native:
                acts, hs, _, hns, y = _native_forward(1, xp, h0, None, w_hh, b_hh, reverse)
                ctx.save_for_backward(acts, hns, hs, w_hh)
                return y.to(xp.dtype), hs[-1].to(xp.dtype, copy=True)
            T, B, G = xp.shape
            H = G // 3
            acts = torch.empty_like(xp)              # r, z, n
            hns = xp.new_empty(T, B, H)              # h W_hn^T + b_hn
            hs = xp.new_empty(T + 1, B, H)
            w_t = w_hh.t()
            hp = xp.new_empty(B, G)
            steps = range(T - 1, -1, -1) if reverse else range(T)
            hs[0] = h0
            for k, t in enumerate(steps):
                _rec_mm(hs[k], w_t, hp)
                if b_hh is not None:
                    hp += b_hh
                a = acts[t]
                torch.add(xp[t, :, :2 * H], hp[:, :2 * H], out=a[:, :2 * H])
                torch.sigmoid(a[:, :2 * H], out=a[:, :2 * H])
                hns[t] = hp[:, 2 * H:]
                n = a[:, 2 * H:]
                torch.addcmul(xp[t, :, 2 * H:], a[:, :H], hp[:, 2 * H:], out=n)
                torch.tanh(n, out=n)
                z = a[:, H:2 * H]
                h = hs[k + 1]
                torch.sub(hs[k], n, out=h)
                h.mul_(z).add_(n)
            y = hs[1:].clone() if not reverse else hs[1:].flip(0)
        ctx.save_for_backward(acts, hns, hs, w_hh)
        return y.contiguous(), hs[T].clone()

    @staticmethod
    def backward(ctx, dy, dhn):
        acts, hns, hs, w_hh = ctx.saved_tensors
        reverse = ctx.reverse
        with torch._C.DisableTorchFunction():
            T, B, G = acts.shape
            H = G // 3
            if ctx.native:
                dX, dHp, dh, _ = _native_backward(1, acts, hs, None, hns, w_hh, reverse, dy, dhn, None)
                hprev = hs[:-1] if not reverse else hs[:-1].flip(0)
                dpf = dHp.reshape(T * B, G)
                dW = ops.gemm(dpf.t(), hprev.reshape(T * B, H)).to(w_hh.dtype)
                db = dpf.sum(0).to(w_hh.dtype) if ctx.has_b else None
                dh0 = dh.to(ctx.dtype) if ctx.needs_input_grad[1] else None
                return dX.to(ctx.dtype), dh0, dW, db, None
            dX = torch.empty_like(acts)
            dHp = torch.empty_like(acts)
            dh = dhn.clone() if dhn is not None else acts.new_zeros(B, H)
            steps = list(range(T - 1, -1, -1) if reverse else range(T))
            for k in range(T - 1, -1, -1):
                t = steps[k]
                if dy is not None:
                    dh += dy[t]
                a = acts[t]
                r, z, n = a[:, :H], a[:, H:2 * H], a[:, 2 * H:]
                dx, dp = dX[t], dHp[t]
                dn = dx[:, 2 * H:]
                torch.mul(dh, 1 - z, out=dn)
                dn *= 1 - n * n                                  # d(pre-tanh)
                torch.mul(dn, r, out=dp[:, 2 * H:])              # d(h W_hn + b_hn)
                torch.mul(dn, hns[t], out=dx[:, :H])
                dx[:, :H] *= r * (1 - r)                         # d(pre-sigmoid r)
                torch.sub(hs[k], n, out=dx[:, H:2 * H])
                dx[:, H:2 * H] *= dh
                dx[:, H:2 * H] *= z * (1 - z)                    # d(pre-sigmoid z)
                dp[:, :2 * H] = dx[:, :2 * H]
                dh.mul_(z)
                dh.addmm_(dp, w_hh)
            hprev = hs[:-1] if not reverse else hs[:-1].flip(0)
            dpf = dHp.reshape(T * B, G)
            dW = ops.gemm(dpf.t(), hprev.reshape(T * B, H)).to(w_hh.dtype)
            db = dpf.sum(0) if ctx.has_b else None
            dh0 = dh if ctx.needs_input_grad[1] else None
        return dX, dh0, dW, db, None


def _project(x, w, b):
    """x W^T + b: on the NPU when big enough, on the NEON kernel for a few rows (streaming, batch 1)."""
    if x.shape[0] * w.shape[0] * w.shape[1] < ops.threshold():
        y = fastmm.linear(x, w, b)
        if y is not None:
            return y
    return ops.linear(x, w, b)


def _run(mod, x, hx, cell):
    """Shared driver: x (B, T, in) if batch_first else (T, B, in). cell = 'lstm' | 'gru'."""
    if mod.batch_first:
        x = x.transpose(0, 1)
    T, B, _ = x.shape
    H, L = mod.hidden_size, mod.num_layers
    D = 2 if mod.bidirectional else 1
    if hx is None:
        z = torch.zeros(L * D, B, H, dtype=x.dtype)
        hx = (z, z.clone()) if cell == "lstm" else z
    h_n, c_n = [], []
    inp = x
    for layer in range(L):
        outs = []
        for d in range(D):
            sfx = f"_l{layer}" + ("_reverse" if d else "")
            w_ih, w_hh = getattr(mod, "weight_ih" + sfx), getattr(mod, "weight_hh" + sfx)
            b_ih = getattr(mod, "bias_ih" + sfx) if mod.bias else None
            b_hh = getattr(mod, "bias_hh" + sfx) if mod.bias else None
            # all timesteps' input projections in one GEMM
            xp = _project(inp.reshape(T * B, -1), w_ih, b_ih).reshape(T, B, -1)
            idx = layer * D + d
            if cell == "lstm":
                y, h, c = _LSTMRec.apply(xp, hx[0][idx], hx[1][idx], w_hh, b_hh, bool(d))
                c_n.append(c)
            else:
                y, h = _GRURec.apply(xp, hx[idx], w_hh, b_hh, bool(d))
            outs.append(y)
            h_n.append(h)
        inp = outs[0] if D == 1 else torch.cat(outs, -1)
        if mod.dropout and mod.training and layer < L - 1:
            inp = F.dropout(inp, mod.dropout, True)
    out = inp.transpose(0, 1) if mod.batch_first else inp
    hn = torch.stack(h_n)
    return (out, (hn, torch.stack(c_n))) if cell == "lstm" else (out, hn)


# ------------------------------------------------------------------------------------
# npu_mode(): nn.LSTM / nn.GRU / the cells end up in torch.lstm / torch.gru / torch.lstm_cell / torch.gru_cell,
# which the mode sees, so unconverted models get the same kernels.
# ------------------------------------------------------------------------------------
def _inputs_ok(x, params):
    return (isinstance(x, torch.Tensor) and x.device.type == "cpu" and x.dtype in (torch.float32, torch.bfloat16)
            and all(p.dtype == x.dtype and p.device.type == "cpu" for p in params) and ops._enabled
            and ops.npu_available() and not norm.in_native() and not torch.jit.is_tracing()
            and not torch.compiler.is_compiling() and not norm._transformed(x))


def functional_rnn(cell, args, kwargs):
    """torch.lstm / torch.gru (the tensor-input form), or None when it isn't covered (PackedSequence, proj_size,
    unbatched input, ...) and PyTorch should run it."""
    if kwargs or len(args) != 9:
        return None
    x, hx, params, has_biases, num_layers, dropout, train, bidirectional, batch_first = args
    if not (isinstance(x, torch.Tensor) and x.dim() == 3 and isinstance(batch_first, bool)):
        return None
    params = list(params)
    per = 4 if has_biases else 2
    D = 2 if bidirectional else 1
    if len(params) != per * num_layers * D or not _inputs_ok(x, params):
        return None
    hs = tuple(hx) if isinstance(hx, (list, tuple)) else (hx,)
    H = params[1].shape[1]
    B = x.shape[0] if batch_first else x.shape[1]
    # proj_size makes h smaller than the cell state
    if len(hs) != (2 if cell == "lstm" else 1) or any(h.shape != (num_layers * D, B, H) or h.dtype != x.dtype
                                                      for h in hs):
        return None
    mod = _Shim(params, per, D, H, num_layers, bool(bidirectional), bool(batch_first), has_biases, dropout, train)
    out, state = _run(mod, x, hs if cell == "lstm" else hs[0], cell)
    return (out, state[0], state[1]) if cell == "lstm" else (out, state)


class _Shim:
    """The attributes _run() reads from a module, built from torch.lstm's flat parameter list."""

    def __init__(self, params, per, D, H, num_layers, bidirectional, batch_first, has_biases, dropout, train):
        self.hidden_size, self.num_layers, self.bidirectional = H, num_layers, bidirectional
        self.batch_first, self.bias, self.dropout, self.training = batch_first, has_biases, dropout, train
        for layer in range(num_layers):
            for d in range(D):
                p = params[(layer * D + d) * per:(layer * D + d + 1) * per]
                sfx = f"_l{layer}" + ("_reverse" if d else "")
                names = ("weight_ih", "weight_hh", "bias_ih", "bias_hh")[:per]
                for n, v in zip(names, p):
                    setattr(self, n + sfx, v)


def functional_cell(cell, args, kwargs):
    """torch.lstm_cell / torch.gru_cell, or None."""
    if kwargs or not 4 <= len(args) <= 6:
        return None
    x, hx, w_ih, w_hh = args[:4]
    b_ih = args[4] if len(args) > 4 else None
    b_hh = args[5] if len(args) > 5 else None
    hs = tuple(hx) if cell == "lstm" else (hx,)
    if not (isinstance(x, torch.Tensor) and x.dim() == 2
            and _inputs_ok(x, [w_ih, w_hh, *hs] + [b for b in (b_ih, b_hh) if b is not None])):
        return None
    B, H = x.shape[0], w_hh.shape[1]
    if any(h.shape != (B, H) for h in hs):
        return None
    xp = _project(x, w_ih, b_ih).reshape(1, B, -1)
    if cell == "lstm":
        _, h, c = _LSTMRec.apply(xp, hs[0], hs[1], w_hh, b_hh, False)
        return h, c
    return _GRURec.apply(xp, hs[0], w_hh, b_hh, False)[1]


class NPULSTM(torch.nn.LSTM):
    def forward(self, input, hx=None):  # noqa: A002
        if not _usable(input, self) or (hx is not None and not isinstance(hx, tuple)):
            return super().forward(input, hx)
        return _run(self, input, hx, "lstm")


class NPUGRU(torch.nn.GRU):
    def forward(self, input, hx=None):  # noqa: A002
        if not _usable(input, self):
            return super().forward(input, hx)
        return _run(self, input, hx, "gru")


def _cell_usable(x, mod):
    return (isinstance(x, torch.Tensor) and x.dim() in (1, 2) and x.device.type == "cpu"
            and x.dtype in (torch.float32, torch.bfloat16) and x.dtype == mod.weight_ih.dtype and ops._enabled
            and ops.npu_available() and not norm.in_native())


def _cell(mod, x, hx, cell):
    one = x.dim() == 1
    if one:
        x = x.unsqueeze(0)
    B, H = x.shape[0], mod.hidden_size
    if hx is None:
        z = x.new_zeros(B, H)
        hx = (z, z) if cell == "lstm" else z
    elif one:
        hx = tuple(h.unsqueeze(0) for h in hx) if cell == "lstm" else hx.unsqueeze(0)
    xp = _project(x, mod.weight_ih, mod.bias_ih if mod.bias else None).reshape(1, B, -1)
    b_hh = mod.bias_hh if mod.bias else None
    if cell == "lstm":
        _, h, c = _LSTMRec.apply(xp, hx[0], hx[1], mod.weight_hh, b_hh, False)
        return (h[0], c[0]) if one else (h, c)
    _, h = _GRURec.apply(xp, hx, mod.weight_hh, b_hh, False)
    return h[0] if one else h


class NPULSTMCell(torch.nn.LSTMCell):
    """nn.LSTMCell (agents, decoders that feed their own output back) on the NEON kernels."""

    def forward(self, input, hx=None):  # noqa: A002
        return _cell(self, input, hx, "lstm") if _cell_usable(input, self) else super().forward(input, hx)


class NPUGRUCell(torch.nn.GRUCell):
    def forward(self, input, hx=None):  # noqa: A002
        return _cell(self, input, hx, "gru") if _cell_usable(input, self) else super().forward(input, hx)
