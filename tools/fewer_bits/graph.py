"""Runs an ONNX graph in PyTorch, because ONNX Runtime has no gradients. It knows the operators of beaker's models."""

import numpy as np
import torch
import torch.nn.functional as F
from onnx import ModelProto, helper, numpy_helper

TYPES = {
    1: torch.float32,
    3: torch.int8,
    6: torch.int32,
    7: torch.int64,
    9: torch.bool,
    10: torch.float16,
    11: torch.float64,
}


def ints(values: torch.Tensor) -> list[int]:
    return [int(v) for v in values.reshape(-1)]


class Net:
    def __init__(self, model: ModelProto, device: str = "cpu"):
        def tensor(proto):
            return torch.from_numpy(np.array(numpy_helper.to_array(proto))).to(device)

        self.weights = {t.name: tensor(t) for t in model.graph.initializer}
        self.outputs = [o.name for o in model.graph.output]
        self.nodes, self.last = [], {}
        for node in model.graph.node:
            how = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            if node.op_type == "Constant":
                self.weights[node.output[0]] = tensor(how["value"])
                continue
            for name in node.input:
                self.last[name] = len(self.nodes)
            self.nodes.append((node.op_type, list(node.input), list(node.output), how))

    def __call__(self, feeds: dict, before=None, after=None) -> list[torch.Tensor]:
        """`before(k, inputs)` is called before step k, and `after(k, output)` may return another output."""
        values = self.weights | feeds | {"": None}
        for k, (kind, inputs, outputs, how) in enumerate(self.nodes):
            given = [values[name] for name in inputs]
            if before:
                before(k, given)
            made = (
                STEPS[kind](how, *given)
                if kind in STEPS
                else getattr(self, kind)(how, *given)
            )
            if after:
                made = after(k, made)
            values |= zip(outputs, made if isinstance(made, (tuple, list)) else [made])
            for name in inputs:  # free the memory
                if (
                    self.last[name] == k
                    and name not in self.outputs
                    and name not in self.weights
                ):
                    values.pop(name, None)
        return [values[name] for name in self.outputs]

    def values_of(self, names) -> dict[str, torch.Tensor]:
        """Weights that are computed in the graph from smaller ones."""
        values = dict(self.weights)
        for kind, inputs, outputs, how in self.nodes:
            if all(name in values for name in inputs) and kind in (
                "Cast",
                "Mul",
                "Add",
            ):
                values[outputs[0]] = STEPS[kind](
                    how, *(values[name] for name in inputs)
                )
        return {name: values[name] for name in names}

    def Conv(self, how, x, w, b=None):
        p = how.get("pads", [0] * 4)
        q = 0
        if p[0] == p[2] and p[1] == p[3]:
            q = (p[0], p[1])
        else:
            x = F.pad(x, (p[1], p[3], p[0], p[2]))
        return F.conv2d(
            x,
            w,
            b,
            how.get("strides", [1, 1]),
            q,
            how.get("dilations", [1, 1]),
            how.get("group", 1),
        )

    def Gemm(self, how, x, w, b=None):
        y = (
            (x.T if how.get("transA") else x)
            @ (w.T if how.get("transB") else w)
            * how.get("alpha", 1.0)
        )
        return y if b is None else y + how.get("beta", 1.0) * b

    def Slice(self, how, x, st, en, ax=None, step=None):
        ax = ints(ax) if ax is not None else range(len(st))
        step = ints(step) if step is not None else [1] * len(st)
        z = [slice(None)] * x.ndim
        for d, b, e, t in zip(ax, ints(st), ints(en), step):
            if t < 0:
                x = x.flip(d)
                assert t == -1
                n = x.shape[d]
                b = n - 1 - (b if b >= 0 else b + n) if b < n else 0
                e = n if e < -n else n - 1 - (e if e >= 0 else e + n)
            z[d] = slice(b, min(e, 2**62))
        return x[tuple(z)]

    def LayerNormalization(self, how, x, w=None, b=None):
        d = how.get("axis", -1)
        return F.layer_norm(x, x.shape[d:], w, b, how.get("epsilon", 1e-5))

    def Gather(self, how, x, i):
        d = how.get("axis", 0) % x.ndim
        j = i.long()
        j = torch.where(j < 0, j + x.shape[d], j)
        y = x.index_select(d, j.reshape(-1))
        return y.reshape([*x.shape[:d], *i.shape, *x.shape[d + 1 :]])

    def Reshape(self, how, x, t):
        t = ints(t)
        return x.reshape([x.shape[k] if n == 0 else n for k, n in enumerate(t)])

    def Pad(self, how, x, p, c=None, ax=None):
        p = ints(p)
        n = len(p) // 2
        q = []
        for d in reversed(range(n)):
            q += [p[d], p[d + n]]
        return (
            F.pad(
                x,
                q,
                how.get("mode", b"constant").decode(),
                0.0 if c is None else float(c),
            )
            if any(q)
            else x
        )

    def Resize(self, how, x, roi=None, sc=None, size=None):
        f = (
            ints(size)[2:]
            if size is not None and size.numel()
            else [round(x.shape[2 + k] * float(sc[2 + k])) for k in range(2)]
        )
        if how["mode"] == b"nearest":
            return F.interpolate(x, f, mode="nearest")
        return F.interpolate(x, f, mode="bilinear", align_corners=False)

    def BatchNormalization(self, how, x, w, b, mean, var):
        return F.batch_norm(x, mean, var, w, b, False, eps=how.get("epsilon", 1e-5))

    def DepthToSpace(self, how, x):
        assert how.get("mode") == b"CRD"
        return F.pixel_shuffle(x, how["blocksize"])

    def AveragePool(self, how, x):
        return F.avg_pool2d(x, how["kernel_shape"], how.get("strides"))

    def TopK(self, how, x, k):
        r = x.topk(int(k), how.get("axis", -1), bool(how.get("largest", 1)))
        return r.values, r.indices

    def Split(self, how, x, n=None):
        d = how.get("axis", 0)
        return x.split(
            ints(n) if n is not None else x.shape[d] // how["num_outputs"], d
        )

    def GridSample(self, how, x, g):
        return F.grid_sample(
            x,
            g,
            {b"linear": "bilinear"}.get(
                how.get("mode"), how.get("mode", b"bilinear").decode()
            ),
            how.get("padding_mode", b"zeros").decode(),
            bool(how.get("align_corners", 0)),
        )

    def Clip(self, how, x, lo=None, hi=None):
        return x.clamp(
            None if lo is None else lo.to(x.dtype).item(),
            None if hi is None else hi.to(x.dtype).item(),
        )

    def ConstantOfShape(self, how, n):
        c = (
            torch.from_numpy(numpy_helper.to_array(how["value"]).copy())
            if "value" in how
            else torch.zeros(1)
        )
        return c.to(n.device).reshape(-1)[0].expand(ints(n)).clone()

    def Concat(self, how, *x):
        return torch.cat(x, how["axis"])

    def MaxPool(self, how, x):
        p = how.get("pads", [0] * 4)
        if any(p):
            x = F.pad(x, (p[1], p[3], p[0], p[2]), value=-1e30)
        return F.max_pool2d(
            x,
            how["kernel_shape"],
            how.get("strides"),
            ceil_mode=bool(how.get("ceil_mode", 0)),
        )

    def Div(self, how, x, y):
        return (
            torch.div(x, y, rounding_mode="trunc")
            if not x.is_floating_point()
            else x / y
        )


def axes(how, t):
    return how["axes"] if "axes" in how else (ints(t) if t is not None else None)


def unsqueeze(x, ax):
    n = x.ndim + len(ax)
    for d in sorted(d % n for d in ax):
        x = x.unsqueeze(d)
    return x


def expand(x, s):
    return x.expand(torch.broadcast_shapes(x.shape, s))


STEPS = {
    "Add": lambda how, x, y: x + y,
    "Sub": lambda how, x, y: x - y,
    "Mul": lambda how, x, y: x * y,
    "Relu": lambda how, x: x.relu(),
    "Sigmoid": lambda how, x: x.sigmoid(),
    "Erf": lambda how, x: x.erf(),
    "Sqrt": lambda how, x: x.sqrt(),
    "Exp": lambda how, x: x.exp(),
    "Log": lambda how, x: x.log(),
    "Abs": lambda how, x: x.abs(),
    "Neg": lambda how, x: -x,
    "Sin": lambda how, x: x.sin(),
    "Cos": lambda how, x: x.cos(),
    "Pow": lambda how, x, y: x**y,
    "Not": lambda how, x: ~x,
    "And": lambda how, x, y: x & y,
    "IsNaN": lambda how, x: x.isnan(),
    "Equal": lambda how, x, y: x == y,
    "Less": lambda how, x, y: x < y,
    "Greater": lambda how, x, y: x > y,
    "Min": lambda how, x, y: torch.minimum(x, y),
    "Max": lambda how, x, y: torch.maximum(x, y),
    "Identity": lambda how, x: x,
    "MatMul": lambda how, x, y: x @ y,
    "Shape": lambda how, x: torch.tensor(
        x.shape[how.get("start", 0) : how.get("end")], device=x.device
    ),
    "Transpose": lambda how, x: x.permute(how["perm"]),
    "Cast": lambda how, x: x.to(TYPES[how["to"]]),
    "Softmax": lambda how, x: x.softmax(how.get("axis", -1)),
    "Where": lambda how, c, x, y: torch.where(c, x, y),
    "Unsqueeze": lambda how, x, t=None: unsqueeze(x, axes(how, t)),
    "Squeeze": lambda how, x, t=None: (
        x.squeeze(tuple(axes(how, t))) if axes(how, t) is not None else x.squeeze()
    ),
    "Expand": lambda how, x, t: expand(x, ints(t)),
    "Tile": lambda how, x, t: x.repeat(ints(t)),
    "GatherElements": lambda how, x, i: x.gather(how.get("axis", 0), i),
    "ReduceSum": lambda how, x, t=None: x.sum(
        axes(how, t), bool(how.get("keepdims", 1))
    ),
    "ReduceMean": lambda how, x, t=None: x.mean(
        axes(how, t), bool(how.get("keepdims", 1))
    ),
    "ReduceMax": lambda how, x, t=None: x.amax(
        axes(how, t), bool(how.get("keepdims", 1))
    ),
    "HardSigmoid": lambda how, x: (
        x * how.get("alpha", 0.2) + how.get("beta", 0.5)
    ).clamp(0, 1),
    "HardSwish": lambda how, x: F.hardswish(x),
    "GlobalAveragePool": lambda how, x: x.mean((2, 3), True),
    "Flatten": lambda how, x: x.flatten(how.get("axis", 1)),
    "Range": lambda how, b, e, d: torch.arange(
        b.item(), e.item(), d.item(), device=b.device
    ),
}
