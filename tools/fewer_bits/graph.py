"""Runs an ONNX graph in PyTorch, for gradients."""

import torch
import torch.nn.functional as F
from onnx import helper, numpy_helper

KIND = {
    1: torch.float32,
    6: torch.int32,
    7: torch.int64,
    9: torch.bool,
    10: torch.float16,
    11: torch.float64,
}


def ints(t):
    return [int(v) for v in t.reshape(-1)]


class Net:
    def __init__(s, model):
        s.g = model.graph
        s.w = {
            t.name: torch.from_numpy(numpy_helper.to_array(t).copy())
            for t in s.g.initializer
        }
        s.nodes = []
        for n in s.g.node:
            a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
            if n.op_type == "Constant":
                s.w[n.output[0]] = torch.from_numpy(
                    numpy_helper.to_array(a["value"]).copy()
                )
            else:
                s.nodes.append((n.op_type, list(n.input), list(n.output), a))
        s.last = {}
        for k, (_, i, _, _) in enumerate(s.nodes):
            for v in i:
                s.last[v] = k
        s.outputs = [o.name for o in s.g.output]

    def __call__(s, feeds, see=None, change=None):
        """see(node number, inputs) is called before each step; change(node number, output) may return another output."""
        v = dict(s.w)
        v.update(feeds)
        v[""] = None
        for k, (op, i, o, a) in enumerate(s.nodes):
            x = [v[n] for n in i]
            if see:
                see(k, x)
            y = getattr(s, op)(a, *x) if hasattr(s, op) else simple[op](a, *x)
            if change:
                y = change(k, y)
            for n, t in zip(o, y if isinstance(y, (tuple, list)) else [y]):
                v[n] = t
            for n in i:
                if s.last.get(n) == k and n not in s.outputs and n not in s.w:
                    v.pop(n, None)
        return [v[n] for n in s.outputs]

    def Conv(s, a, x, w, b=None):
        p = a.get("pads", [0] * 4)
        q = 0
        if p[0] == p[2] and p[1] == p[3]:
            q = (p[0], p[1])
        else:
            x = F.pad(x, (p[1], p[3], p[0], p[2]))
        return F.conv2d(
            x,
            w,
            b,
            a.get("strides", [1, 1]),
            q,
            a.get("dilations", [1, 1]),
            a.get("group", 1),
        )

    def Gemm(s, a, x, w, b=None):
        y = (
            (x.T if a.get("transA") else x)
            @ (w.T if a.get("transB") else w)
            * a.get("alpha", 1.0)
        )
        return y if b is None else y + a.get("beta", 1.0) * b

    def Slice(s, a, x, st, en, ax=None, step=None):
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

    def LayerNormalization(s, a, x, w=None, b=None):
        d = a.get("axis", -1)
        return F.layer_norm(x, x.shape[d:], w, b, a.get("epsilon", 1e-5))

    def Gather(s, a, x, i):
        d = a.get("axis", 0) % x.ndim
        j = i.long()
        j = torch.where(j < 0, j + x.shape[d], j)
        y = x.index_select(d, j.reshape(-1))
        return y.reshape([*x.shape[:d], *i.shape, *x.shape[d + 1 :]])

    def Reshape(s, a, x, t):
        t = ints(t)
        return x.reshape([x.shape[k] if n == 0 else n for k, n in enumerate(t)])

    def Pad(s, a, x, p, c=None, ax=None):
        p = ints(p)
        n = len(p) // 2
        q = []
        for d in reversed(range(n)):
            q += [p[d], p[d + n]]
        return (
            F.pad(
                x,
                q,
                a.get("mode", b"constant").decode(),
                0.0 if c is None else float(c),
            )
            if any(q)
            else x
        )

    def Resize(s, a, x, roi=None, sc=None, size=None):
        assert a["mode"] == b"nearest", a
        f = (
            ints(size)[2:]
            if size is not None and size.numel()
            else [round(x.shape[2 + k] * float(sc[2 + k])) for k in range(2)]
        )
        return F.interpolate(x, f, mode="nearest")

    def TopK(s, a, x, k):
        r = x.topk(int(k), a.get("axis", -1), bool(a.get("largest", 1)))
        return r.values, r.indices

    def Split(s, a, x, n=None):
        d = a.get("axis", 0)
        return x.split(ints(n) if n is not None else x.shape[d] // a["num_outputs"], d)

    def GridSample(s, a, x, g):
        return F.grid_sample(
            x,
            g,
            {b"linear": "bilinear"}.get(
                a.get("mode"), a.get("mode", b"bilinear").decode()
            ),
            a.get("padding_mode", b"zeros").decode(),
            bool(a.get("align_corners", 0)),
        )

    def Clip(s, a, x, lo=None, hi=None):
        return x.clamp(
            None if lo is None else lo.to(x.dtype).item(),
            None if hi is None else hi.to(x.dtype).item(),
        )

    def Constantofshape(s):
        pass

    def ConstantOfShape(s, a, n):
        c = (
            torch.from_numpy(numpy_helper.to_array(a["value"]).copy())
            if "value" in a
            else torch.zeros(1)
        )
        return c.reshape(-1)[0].expand(ints(n)).clone()

    def Concat(s, a, *x):
        return torch.cat(x, a["axis"])

    def MaxPool(s, a, x):
        p = a.get("pads", [0] * 4)
        if any(p):
            x = F.pad(x, (p[1], p[3], p[0], p[2]), value=-1e30)
        return F.max_pool2d(
            x,
            a["kernel_shape"],
            a.get("strides"),
            ceil_mode=bool(a.get("ceil_mode", 0)),
        )

    def Div(s, a, x, y):
        return (
            torch.div(x, y, rounding_mode="trunc")
            if not x.is_floating_point()
            else x / y
        )


def axes(a, t):
    return a["axes"] if "axes" in a else (ints(t) if t is not None else None)


def unsqueeze(x, ax):
    n = x.ndim + len(ax)
    for d in sorted(d % n for d in ax):
        x = x.unsqueeze(d)
    return x


def expand(x, s):
    return x.expand(torch.broadcast_shapes(x.shape, s))


simple = dict(
    Add=lambda a, x, y: x + y,
    Sub=lambda a, x, y: x - y,
    Mul=lambda a, x, y: x * y,
    Relu=lambda a, x: x.relu(),
    Sigmoid=lambda a, x: x.sigmoid(),
    Erf=lambda a, x: x.erf(),
    Sqrt=lambda a, x: x.sqrt(),
    Exp=lambda a, x: x.exp(),
    Log=lambda a, x: x.log(),
    Abs=lambda a, x: x.abs(),
    Neg=lambda a, x: -x,
    Sin=lambda a, x: x.sin(),
    Cos=lambda a, x: x.cos(),
    Pow=lambda a, x, y: x**y,
    Not=lambda a, x: ~x,
    And=lambda a, x, y: x & y,
    IsNaN=lambda a, x: x.isnan(),
    Equal=lambda a, x, y: x == y,
    Less=lambda a, x, y: x < y,
    Greater=lambda a, x, y: x > y,
    Min=lambda a, x, y: torch.minimum(x, y),
    Max=lambda a, x, y: torch.maximum(x, y),
    Identity=lambda a, x: x,
    MatMul=lambda a, x, y: x @ y,
    Shape=lambda a, x: torch.tensor(x.shape[a.get("start", 0) : a.get("end")]),
    Transpose=lambda a, x: x.permute(a["perm"]),
    Cast=lambda a, x: x.to(KIND[a["to"]]),
    Softmax=lambda a, x: x.softmax(a.get("axis", -1)),
    Where=lambda a, c, x, y: torch.where(c, x, y),
    Unsqueeze=lambda a, x, t=None: unsqueeze(x, axes(a, t)),
    Squeeze=lambda a, x, t=None: (
        x.squeeze(tuple(axes(a, t))) if axes(a, t) is not None else x.squeeze()
    ),
    Expand=lambda a, x, t: expand(x, ints(t)),
    Tile=lambda a, x, t: x.repeat(ints(t)),
    GatherElements=lambda a, x, i: x.gather(a.get("axis", 0), i),
    ReduceSum=lambda a, x, t=None: x.sum(axes(a, t), bool(a.get("keepdims", 1))),
    ReduceMean=lambda a, x, t=None: x.mean(axes(a, t), bool(a.get("keepdims", 1))),
    ReduceMax=lambda a, x, t=None: x.amax(axes(a, t), bool(a.get("keepdims", 1))),
    HardSigmoid=lambda a, x: (x * a.get("alpha", 0.2) + a.get("beta", 0.5)).clamp(0, 1),
    HardSwish=lambda a, x: F.hardswish(x),
    GlobalAveragePool=lambda a, x: x.mean((2, 3), True),
    Flatten=lambda a, x: x.flatten(a.get("axis", 1)),
    Range=lambda a, b, e, d: torch.arange(b.item(), e.item(), d.item()),
)
