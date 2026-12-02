"""optimize_for_inference(): a model rewritten for the fastest forward pass.

    fast = rk3588_torch.optimize_for_inference(model, example_inputs=x)
    with torch.inference_mode(), rk3588_torch.npu_mode():
        y = fast(x)

1. eval mode;
2. every BatchNorm that directly follows a convolution or linear layer is folded into that layer's weight and bias
   (the BatchNorm becomes nn.Identity), which removes a whole CPU pass over each feature map;
3. layers are swapped for their NPU versions (convert());
4. a ReLU that is the only consumer of a layer's output runs in the NPU output stage, also outside nn.Sequential
   (ResNet's conv -> bn -> self.relu).

With example_inputs the rewrite is driven by what the model actually does: the forward pass is traced, a layer's
BatchNorm / ReLU is only fused when it is the one and only thing that reads that output, in every call, and the
result is compared with the original model's on the example; if it differs, the original behaviour is kept.
Without example_inputs only adjacent modules inside nn.Sequential containers are fused (Linear layers only when an
example shows their input is 2-D, since BatchNorm1d normalizes dim 1). The returned model is for inference only.
"""
import copy
import warnings

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from . import mode as _mode
from . import norm, ops

_CONVS = (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d)
_TCONVS = (torch.nn.ConvTranspose1d, torch.nn.ConvTranspose2d, torch.nn.ConvTranspose3d)
_BN_NAMES = ("BatchNorm1d", "BatchNorm2d", "BatchNorm3d", "SyncBatchNorm",
             "NPUBatchNorm1d", "NPUBatchNorm2d", "NPUBatchNorm3d")
_RELU_FUNCS = {F.relu, torch.relu, torch.Tensor.relu, F.relu_, torch.relu_, torch.Tensor.relu_}
# calls that only look at a tensor's shape or type (they don't consume its values)
_METADATA = {"shape", "size", "dim", "ndim", "dtype", "device", "numel", "is_floating_point", "requires_grad",
             "ndimension", "layout", "is_contiguous", "stride", "data_ptr", "is_cuda", "is_inference", "_version",
             "is_leaf", "grad_fn", "names", "__len__", "is_meta", "is_sparse", "element_size", "nelement"}


def _is_bn(m):
    return type(m).__name__ in _BN_NAMES and isinstance(m, torch.nn.modules.batchnorm._BatchNorm)


def _is_layer(m):
    return isinstance(m, _CONVS + _TCONVS + (torch.nn.Linear,))


def _plain(m):
    """A module whose parameters can safely be rewritten: no hooks, no parametrization, no custom forward."""
    if m._forward_hooks or m._forward_pre_hooks or m._backward_hooks:
        return False
    if hasattr(m, "parametrizations") or hasattr(m, "weight_g") or hasattr(m, "weight_orig"):
        return False
    for base in (torch.nn.Linear,) + _CONVS + _TCONVS:
        if isinstance(m, base):
            cls = type(m)
            return cls is base or cls.__module__.startswith(("torch.nn", __package__))
    return True


def _tensors(obj):
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, (list, tuple)):
        for o in obj:
            yield from _tensors(o)
    elif isinstance(obj, dict):
        for o in obj.values():
            yield from _tensors(o)


# ---------------------------------------------------------------------------------------
# tracing: which operations read each layer's output
# ---------------------------------------------------------------------------------------
class _Trace(TorchFunctionMode):
    """Runs the model once and records, for every tracked tensor, the operations that consume it."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.uses = {}          # id(tensor) -> [(op kind, module that ran it or None)]
        self.alive = []         # tracked tensors are kept alive so ids stay unique
        self.calls = {}         # layer name -> [(output id, input ndim)]
        self.stack = []         # modules currently executing
        self.bn_calls = {}      # bn name -> [input id]
        self.relu_calls = {}    # relu module name -> [(input id, input was a tracked layer output)]
        self.overwritten = {}   # id(tensor) -> uses of the value an in-place ReLU then replaced
        self.names = {m: n for n, m in model.named_modules()}

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = getattr(func, "__name__", "")
        kind = None
        if name not in _METADATA and name != "__get__":
            kind = "relu" if func in _RELU_FUNCS else "bn" if func is F.batch_norm else name
            for t in _tensors((args, kwargs)):
                u = self.uses.get(id(t))
                if u is not None:
                    u.append((kind, self.stack[-1] if self.stack else None))
        out = func(*args, **kwargs)
        if kind == "relu" and args and out is args[0] and id(out) in self.uses:
            # ReLU(inplace=True): later reads of this object see the ReLU's output, not the layer's
            self.overwritten[id(out)] = self.uses.pop(id(out))
        return out

    def run(self, inputs, kwargs):
        handles = []
        for m, name in self.names.items():
            handles.append(m.register_forward_pre_hook(self._pre(name)))
            handles.append(m.register_forward_hook(self._post(name)))
        try:
            # (ops are off here: the npu_mode only upcasts bf16 matmuls, which are very slow on this CPU)
            with torch.no_grad(), _mode.npu_mode(calibrate=False), self:
                out = self.model(*inputs, **kwargs)
        finally:
            for h in handles:
                h.remove()
        self.outputs = {id(t) for t in _tensors(_unpack_output(out))}
        return out

    def _pre(self, name):
        def hook(m, args):
            if _is_bn(m) and args:
                self.bn_calls.setdefault(name, []).append(id(args[0]))
            if type(m) is torch.nn.ReLU and args:
                # an id only identifies a tensor while that tensor is alive: untracked inputs (a residual sum, ...)
                # are freed after the call and their ids get reused by later tracked outputs
                self.relu_calls.setdefault(name, []).append((id(args[0]), id(args[0]) in self.uses))
            self.stack.append(name)
        return hook

    def _post(self, name):
        def hook(m, args, out):
            self.stack.pop()
            if _is_layer(m) and isinstance(out, torch.Tensor):
                self.uses[id(out)] = []
                self.alive.append(out)
                self.calls.setdefault(name, []).append((id(out), args[0].dim() if args else 0))
            if _is_bn(m) and isinstance(out, torch.Tensor):
                self.uses[id(out)] = []          # a BatchNorm output may feed a ReLU once the BN is folded
                self.alive.append(out)
                self.calls.setdefault(name, []).append((id(out), out.dim()))
        return hook


def _unpack_output(out):
    if hasattr(out, "to_tuple"):                 # Hugging Face ModelOutput
        return out.to_tuple()
    if hasattr(out, "__dataclass_fields__"):
        return [getattr(out, k) for k in out.__dataclass_fields__]
    return out


def _sole_use(tr, oid, kind):
    """True if the tensor's value is consumed exactly once, by an op of this kind, and is not a model output."""
    if oid in tr.overwritten:                     # the value ended with an in-place ReLU
        u = tr.overwritten[oid]
    else:
        u = tr.uses.get(oid, [])
        if oid in tr.outputs:
            return False
    return len(u) == 1 and u[0][0] == kind


def _traced_bn_pairs(tr, modules):
    pairs = []
    producer = {oid: name for name, calls in tr.calls.items() if _is_layer(modules[name]) for oid, _ in calls}
    for bn_name, inputs in tr.bn_calls.items():
        layers = {producer.get(i) for i in inputs}
        if len(layers) != 1 or None in layers:
            continue
        layer_name = next(iter(layers))
        calls = tr.calls.get(layer_name, [])
        if sorted(i for i, _ in calls) != sorted(inputs):
            continue                              # the layer is also used somewhere without this BatchNorm
        if not all(_sole_use(tr, i, "bn") and tr.uses[i][0][1] == bn_name for i in inputs):
            continue
        if isinstance(modules[layer_name], torch.nn.Linear) and any(nd != 2 for _, nd in calls):
            continue
        pairs.append((layer_name, bn_name))
    return pairs


def _sequential_bn_pairs(model, linear_ok=frozenset()):
    pairs = []
    for prefix, m in model.named_modules():
        if not isinstance(m, torch.nn.Sequential):
            continue
        items = list(m._modules.items())
        for (an, a), (bn, b) in zip(items, items[1:]):
            full_a = f"{prefix}.{an}" if prefix else an
            if _is_layer(a) and _is_bn(b) and (not isinstance(a, torch.nn.Linear) or full_a in linear_ok):
                pairs.append((full_a, f"{prefix}.{bn}" if prefix else bn))
    return pairs


# ---------------------------------------------------------------------------------------
# folding
# ---------------------------------------------------------------------------------------
def fold_batch_norm(layer, bn):
    """Fold an eval-mode BatchNorm that follows `layer` (Conv*, ConvTranspose* or Linear) into the layer's weight
    and bias, in place. Returns False (and changes nothing) if it can't be done."""
    if bn.running_mean is None or bn.running_var is None:
        return False
    w = layer.weight
    channels = bn.num_features
    transposed = isinstance(layer, _TCONVS)
    if isinstance(layer, torch.nn.Linear):
        out_channels = layer.out_features
    else:
        out_channels = layer.out_channels
    if out_channels != channels or not w.is_floating_point():
        return False
    with torch.no_grad():
        scale = torch.rsqrt(bn.running_var.double() + bn.eps)
        if bn.weight is not None:
            scale = scale * bn.weight.double()
        shift = -bn.running_mean.double() * scale
        if bn.bias is not None:
            shift = shift + bn.bias.double()
        if transposed:                            # weight (in, out / groups, k...)
            g = layer.groups
            per_in = scale.reshape(g, -1).repeat_interleave(w.shape[0] // g, dim=0)
            new_w = w.double() * per_in.reshape(w.shape[0], w.shape[1], *([1] * (w.dim() - 2)))
        else:
            new_w = w.double() * scale.reshape(-1, *([1] * (w.dim() - 1)))
        new_b = shift if layer.bias is None else layer.bias.double() * scale + shift
        layer.weight = torch.nn.Parameter(new_w.to(w.dtype), requires_grad=w.requires_grad)
        layer.bias = torch.nn.Parameter(new_b.to(w.dtype), requires_grad=w.requires_grad)
    return True


def _set_module(model, name, new):
    parent, _, leaf = name.rpartition(".")
    owner = model.get_submodule(parent) if parent else model
    # a module registered under several names (shared) is replaced everywhere it appears
    old = owner._modules[leaf]
    for m in model.modules():
        for k, child in list(m._modules.items()):
            if child is old:
                m._modules[k] = new


def _fold(model, pairs):
    modules = dict(model.named_modules())
    used_weights = {}
    for m in model.modules():
        w = m._parameters.get("weight")
        if w is not None:
            used_weights[id(w)] = used_weights.get(id(w), 0) + 1
    done, folded_layers = [], set()
    for layer_name, bn_name in pairs:
        layer, bn = modules[layer_name], modules[bn_name]
        if layer_name in folded_layers or not _plain(layer) or not _plain(bn) or used_weights.get(id(layer.weight), 0) > 1:
            continue                              # tied weights must keep their values
        if fold_batch_norm(layer, bn):
            _set_module(model, bn_name, torch.nn.Identity())
            folded_layers.add(layer_name)
            done.append((layer_name, bn_name))
    return done


# ---------------------------------------------------------------------------------------
# ReLU fusion outside nn.Sequential
# ---------------------------------------------------------------------------------------
def _fuse_traced_relu(model, tr):
    """After folding and convert(): give every layer whose output is only ever read by a ReLU the fused epilogue."""
    modules = dict(model.named_modules())
    fused, fused_outputs = [], set()
    for name, calls in tr.calls.items():
        layer = modules.get(name)
        if not isinstance(layer, _mode._FUSABLE) or layer.fused_relu or layer._forward_hooks:
            continue
        if calls and all(_sole_use(tr, oid, "relu") for oid, _ in calls):
            layer.fused_relu = True
            fused.append(name)
            fused_outputs.update(oid for oid, _ in calls)
    # the nn.ReLU modules: dedicated to fused outputs -> pass-through; shared with other call sites -> skip marked
    for name, inputs in tr.relu_calls.items():
        relu = modules.get(name)
        if type(relu) is not torch.nn.ReLU or relu._forward_hooks or relu._forward_pre_hooks:
            continue
        hit = [tracked and i in fused_outputs for i, tracked in inputs]
        if all(hit):
            _set_module(model, name, _mode._FusedReLU())
        elif any(hit):
            relu.__class__ = _mode._ReusableReLU
    return fused


def _call_inputs(example_inputs):
    if example_inputs is None:
        return None, None
    if isinstance(example_inputs, dict):
        return (), example_inputs
    if isinstance(example_inputs, (tuple, list)):
        return tuple(example_inputs), {}
    return (example_inputs,), {}


def _outputs_close(a, b, tol):
    ta, tb = list(_tensors(_unpack_output(a))), list(_tensors(_unpack_output(b)))
    if len(ta) != len(tb):
        return False
    for x, y in zip(ta, tb):
        if x.shape != y.shape:
            return False
        if not x.is_floating_point():
            if not torch.equal(x, y):
                return False
            continue
        x, y = x.double(), y.double()
        fin = torch.isfinite(x)
        if not torch.equal(fin, torch.isfinite(y)):
            return False
        ref = x[fin]
        if ref.numel() and (y[fin] - ref).norm().item() > tol * (ref.norm().item() + 1e-12):
            return False
    return True


def _run(model, inputs, kwargs, npu):
    with torch.no_grad(), norm.native():
        if npu:
            with _mode.npu_mode(calibrate=False):
                return model(*inputs, **kwargs)
        return model(*inputs, **kwargs)


def optimize_for_inference(model, example_inputs=None, fold_bn=True, fuse_relu=True, convert=True, inplace=False,
                           tolerance=1e-2, verbose=False):
    """Return `model` rewritten for inference (see the module docstring). example_inputs: a tensor, a tuple of
    positional arguments or a dict of keyword arguments. inplace=False works on a deep copy. The report of what was
    done is left in the returned model's `_rk_inference` attribute."""
    if not inplace:
        model = copy.deepcopy(model)
    model.eval()
    inputs, kwargs = _call_inputs(example_inputs)
    report = {"folded_bn": [], "fused_relu": [], "verified": None}
    trace, reference, pristine = None, None, None

    if inputs is not None:
        was = ops.is_enabled()
        ops.set_enabled(False)                    # the reference and the trace run on the CPU
        try:
            reference = _run(model, inputs, kwargs, True)     # ops are off: only the mode's CPU bf16 upcast
            pristine = copy.deepcopy(model)
            trace = _Trace(model)
            trace.run(inputs, kwargs)
        finally:
            ops.set_enabled(was)

    if fold_bn:
        modules = dict(model.named_modules())
        if trace is not None:
            pairs = _traced_bn_pairs(trace, modules)
        else:
            pairs = _sequential_bn_pairs(model)
        report["folded_bn"] = _fold(model, pairs)

    if fuse_relu and trace is not None and report["folded_bn"]:
        # the graph changed (a layer's output now goes where its BatchNorm's output went): trace again
        was = ops.is_enabled()
        ops.set_enabled(False)
        try:
            trace = _Trace(model)
            trace.run(inputs, kwargs)
        finally:
            ops.set_enabled(was)

    if convert:
        _mode.convert(model, fuse_relu)
        if fuse_relu and trace is not None:
            report["fused_relu"] = _fuse_traced_relu(model, trace)

    if reference is not None:
        out = _run(model, inputs, kwargs, False)
        report["verified"] = _outputs_close(reference, out, tolerance)
        if not report["verified"]:
            warnings.warn("rk3588_torch.optimize_for_inference: the rewritten model's output on example_inputs does "
                          "not match the original's; returning the model with layers converted only", RuntimeWarning)
            model = pristine
            if convert:
                _mode.convert(model, False)
            report.update(folded_bn=[], fused_relu=[])

    for p in model.parameters():
        p.requires_grad_(False)
    model._rk_inference = report
    if verbose:
        print(f"optimize_for_inference: folded {len(report['folded_bn'])} BatchNorm layers, fused "
              f"{len(report['fused_relu'])} ReLUs outside nn.Sequential, verified={report['verified']}")
    return model
