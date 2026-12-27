"""Rewrites beaker's models for WebGPU: webgpu_graphs.py [MODEL...] writes MODEL.gpu-f32.onnx and MODEL.gpu-f16.onnx

ONNX Runtime Web runs an operator on the CPU if its WebGPU backend does not support it, which costs two copies and prevents graph
capture. These graphs compute the same as the released ones, but only with operators that WebGPU supports:

  detect    selects the 300 best boxes with Gather instead of Tile and GatherElements on 64-bit integers. It has one output of
            [1, 300, 10] with the boxes, logits and directions, because graph capture failed with several outputs.
  species   has a fixed batch size of 1 and a second input `known` (0 or 1), instead of NaN for an unknown place or day.
  cutout    replaces DeformConv with GridSample and a 1x1 Conv. It uses opset 19, because the WebGPU backend only supports the GridSample of
            opsets 16 to 19.
  quality   scores only the whole photo, not the 400 blocks that beaker ignores, and uses ordinary convolutions instead of
            dynamically quantized ones.

gpu-f32 computes in 32 bits and gpu-f16 in 16 bits, which needs a GPU with `shader-f16`. Both store the 8-bit weights of the released
files. In gpu-f16 the operators in EXACT stay in 32 bits, mostly those that handle coordinates.
"""

import argparse
import collections
import os
import re
import tempfile
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto as T, helper as h, numpy_helper as nh

FILE = dict(
    detect="bird-orientation-detector-v2.0.0-2584a6a18bbea49020e3568943784044",
    species="bird-species-model-v1.0.0-d21f1df4a77821702f722920355fee03",
    cutout="birefnet-lite-768-8-bit-466128ea8a8ad1c282b6338b65ef0d05",
    quality="quality-model-v1-8691fda05ee55c8552c412e5e62551cb",
)
SHAPE = dict(
    species=dict(photo=[1, 3, 336, 336], place=[1, 3], known=[1, 3]),
    quality=dict(input=[1, 3, 224, 224]),
)
EXACT = dict(
    detect=r"/(bn|norm)/(Pow|ReduceMean_1|Add|Sqrt)_|^/transformer/[A-Z]|^/[A-Z]\w*$|^boxes$|/embeddings/|cross_attn/(Add|Mul|Sub|Div|Slice|Unsq|Gather|Transpose_1_|Reshape_4_)",
    species=r"^/place/|^/Slice|^/IsNaN",
    cutout=r"_grid$|_x$|_y$|_xy$",
    quality=r"^$",
)
NOFUSE = [
    "ConvBNFusion",
    "ConvMulFusion",
    "ConvAddFusion",
    "MatMulAddFusion",
    "MatMulBNFusion",
    "MatMul_BatchNormalization_Fusion",
    "GemmActivationFusion",
    "ReshapeFusion",
    "LayerNormFusion",
    "GeluFusion",
]


def unquantize(m):
    """Turns DynamicQuantizeLinear, ConvInteger, Cast and Mul into one Conv, and the same with MatMulInteger into a MatMul."""
    g = m.graph
    weights = {t.name: nh.to_array(t) for t in g.initializer}
    use = collections.defaultdict(list)
    for n in g.node:
        for i in n.input:
            use[i].append(n)
    made = {o: n for n in g.node for o in n.output}
    gone = set()
    new = {}
    for n in g.node:
        if n.op_type not in ("ConvInteger", "MatMulInteger"):
            continue
        (cast,) = use[n.output[0]]
        (mul,) = use[cast.output[0]]
        dq = made[n.input[0]]
        scale = made[mul.input[1]]
        assert dq.op_type == "DynamicQuantizeLinear" and scale.input[0] == dq.output[1]
        w = (
            weights[n.input[1]].astype(np.float32) - np.float32(weights[n.input[3]])
        ) * weights[scale.input[1]]
        name = n.input[1].replace("_quantized", ".f32")
        g.initializer.append(nh.from_array(w.astype(np.float32), name))
        k = h.make_node(
            "Conv" if n.op_type == "ConvInteger" else "MatMul",
            [dq.input[0], name],
            [mul.output[0]],
            name=n.name or n.output[0],
        )
        k.attribute.extend(n.attribute)
        new[id(n)] = k
        gone |= {id(x) for x in (cast, mul, dq, scale)}
    nodes = [new.get(id(n), n) for n in g.node if id(n) not in gone]
    nodes = [onnx.NodeProto.FromString(n.SerializeToString()) for n in nodes]
    del g.node[:]
    g.node.extend(nodes)
    return m


def photo_only(m):
    """Replaces MaxRoiPool with a MaxPool of the whole photo. On a 7x7 feature map, the 2x2 output covers rows 0-3 and 4-6."""
    g = m.graph
    for k, n in enumerate(list(g.node)):
        if n.op_type == "MaxRoiPool":
            new = h.make_node(
                "MaxPool",
                [n.input[0]],
                list(n.output),
                name="whole_photo",
                kernel_shape=[4, 4],
                strides=[4, 4],
                pads=[0, 0, 1, 1],
            )
            g.node.remove(n)
            g.node.insert(k, new)
        if n.op_type == "Reshape" and n.output[0] == "output":
            last = n.input[0]
            g.node.remove(
                n
            )  # The shape is right without it. Graph capture does not record a final Reshape, so every later run returned the first answer
    for n in g.node:
        if n.output[0] == last:
            n.output[0] = "output"
    d = g.output[0].type.tensor_type.shape.dim
    d[0].dim_value = 1
    d[1].dim_value = 1
    return prune(m)


def replace(m, names, new):
    """Replaces the operators that compute `names` with new ones, and removes everything that is no longer used."""
    nodes = [
        onnx.NodeProto.FromString(n.SerializeToString())
        for n in m.graph.node
        if not set(n.output) & set(names)
    ]
    del m.graph.node[:]
    m.graph.node.extend(nodes + new)
    return prune(order(m))


def gpu_detect(m):
    t = "/transformer/"
    m.graph.initializer.append(nh.from_array(np.int64([300]), "n300"))
    # With several outputs, ONNX Runtime Web 1.31.1 released the output buffers after the first run of a captured graph
    m.graph.node.append(
        h.make_node(
            "Concat", ["boxes", "logits", "directions"], ["all"], name="all", axis=2
        )
    )
    del m.graph.output[:]
    m.graph.output.append(h.make_tensor_value_info("all", T.FLOAT, [1, 300, 10]))
    return replace(
        m,
        [t + "GatherElements_output_0"],
        [
            h.make_node(
                "Cast", [t + "TopK_output_1"], ["best32"], name="best32", to=T.INT32
            ),
            h.make_node("Reshape", ["best32", "n300"], ["best"], name="best"),
            h.make_node(
                "Gather",
                [t + "Concat_8_output_0", "best"],
                [t + "GatherElements_output_0"],
                name="best_boxes",
                axis=1,
            ),
        ],
    )


def gpu_species(m):
    g = m.graph
    weights = {t.name: nh.to_array(t) for t in g.initializer}
    p = "/place/"
    a = "/answer/"
    {o: n for n in g.node for o in n.output}

    def use(o):
        return [n for n in g.node if o in n.input]

    g.input.append(h.make_tensor_value_info("known", T.FLOAT, [1, 3]))

    def constant(n, v):
        return (g.initializer.append(nh.from_array(v, n)), n)[1]

    w, t = weights["answer.weight"], weights[a + "Exp_output_0"]
    f = np.float32
    new = [
        h.make_node("Identity", ["place"], [p + "Where_output_0"], name="place_"),
        h.make_node(
            "Gather",
            ["known", constant("two", np.int32(2))],
            [p + "Cast_1_output_0"],
            name="day",
            axis=1,
        ),
    ]
    new += [
        h.make_node(
            "Gather",
            ["known", constant("zero", np.int32(0))],
            ["north"],
            name="north",
            axis=1,
        ),
        h.make_node(
            "Gather",
            ["known", constant("one", np.int32(1))],
            ["east"],
            name="east",
            axis=1,
        ),
        h.make_node("Mul", ["north", "east"], [p + "Cast_output_0"], name="both"),
    ]
    for out, v in ((a + "Gather_2_output_0", w), (a + "Gather_1_output_0", t)):
        new += [
            h.make_node(
                "Mul",
                [p + "Cast_output_0", constant(out + ".d", f([v[1] - v[0]]))],
                [out + ".m"],
                name=out + ".m",
            ),
            h.make_node(
                "Add", [out + ".m", constant(out + ".a", f([v[0]]))], [out], name=out
            ),
        ]
    return replace(
        m,
        [
            p + "Where_output_0",
            p + "Cast_1_output_0",
            p + "Cast_output_0",
            a + "Gather_2_output_0",
            a + "Gather_1_output_0",
        ],
        new,
    )


def to_19(m):
    """Lowers the opset to 19. Gelu needs opset 20, so it is written out; ONNX Runtime fuses it again when it opens the file."""
    g = m.graph
    nodes = []
    g.initializer.extend(
        [
            nh.from_array(np.float32(v), k)
            for k, v in (("root2", 2**0.5), ("unit", 1), ("half", 0.5))
        ]
    )
    for n in g.node:
        if n.op_type != "Gelu":
            nodes.append(n)
            continue
        o, x = n.output[0], n.input[0]
        nodes += [
            h.make_node("Div", [x, "root2"], [o + ".1"], name=o + ".1"),
            h.make_node("Erf", [o + ".1"], [o + ".2"], name=o + ".2"),
            h.make_node("Add", [o + ".2", "unit"], [o + ".3"], name=o + ".3"),
            h.make_node("Mul", [x, o + ".3"], [o + ".4"], name=o + ".4"),
            h.make_node("Mul", [o + ".4", "half"], [o], name=o),
        ]
    nodes = [onnx.NodeProto.FromString(n.SerializeToString()) for n in nodes]
    del g.node[:]
    g.node.extend(nodes)
    for o in m.opset_import:
        if o.domain == "":
            o.version = 19
    return m


def prune(m):
    g = m.graph
    made = {o: n for n in g.node for o in n.output}
    keep = set()
    todo = [o.name for o in g.output]
    seen = set()
    while todo:
        i = todo.pop()
        if i in seen:
            continue
        seen.add(i)
        if i in made:
            keep.add(id(made[i]))
            todo += made[i].input
    nodes = [n for n in g.node if id(n) in keep]
    nodes = [onnx.NodeProto.FromString(n.SerializeToString()) for n in nodes]
    ini = [
        onnx.TensorProto.FromString(t.SerializeToString())
        for t in g.initializer
        if t.name in seen
    ]
    del g.node[:], g.initializer[:], g.value_info[:]
    g.node.extend(nodes)
    g.initializer.extend(ini)
    return m


PIECES = {}


def grid(m):
    """Replaces DeformConv: GridSample reads all sampling points, and a 1x1 Conv applies the kernel. tools/coreml.py does the same."""
    g = m.graph
    weights = {t.name: nh.to_array(t) for t in g.initializer}
    S = {
        v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
        for v in g.value_info
    }
    nodes = []
    add = []

    def const(name, v):
        if name not in {t.name for t in add}:
            add.append(nh.from_array(v, name))
        return name

    for n in g.node:
        if n.op_type != "DeformConv":
            nodes.append(n)
            continue
        x, w, off, b, mask = n.input
        at = {a.name: h.get_attribute_value(a) for a in n.attribute}
        o = n.output[0]
        assert (
            at["strides"] == [1, 1] == at["dilations"]
            and at["group"] == at["offset_group"] == 1
        )
        W = weights[w]
        _, constant, KH, KW = W.shape
        P = KH * KW
        _, _, H_, W_ = S[off]
        # The (row, column) of each sampling point before the learned offset, scaled to -1..1, where the center of pixel p is (2p+1)/size-1
        ky, kx = np.meshgrid(
            np.arange(KH) - at["pads"][0], np.arange(KW) - at["pads"][1], indexing="ij"
        )
        y, xx = np.meshgrid(np.arange(H_), np.arange(W_), indexing="ij")
        size = np.float32([H_, W_])
        place = np.float32((2 * np.stack([y, xx], -1)[None] + 1) / size - 1)
        step = np.float32(
            2 * np.stack([ky, kx], -1).reshape(P, 1, 1, 2) / size
        )  # P,H,W,(y,x)

        def N(op, i, s, **k):
            return (nodes.append(h.make_node(op, i, [o + s], name=o + s, **k)), o + s)[
                1
            ]

        r = N("Reshape", [off, const(o + "_s1", np.int64([P, 2, H_, W_]))], "_a_xy")
        r = N("Transpose", [r], "_b_xy", perm=[0, 2, 3, 1])
        r = N("Mul", [r, const(o + "_f", 2 / size)], "_c_xy")
        r = N("Add", [r, const(f"base.{H_}.{W_}.{KH}", place + step)], "_d_xy")
        ys = N(
            "Slice",
            [
                r,
                const(o + ".i0", np.int64([0])),
                const(o + ".i1", np.int64([1])),
                const(o + ".i3", np.int64([3])),
            ],
            "_y",
        )
        xs = N(
            "Slice", [r, o + ".i1", const(o + ".i2", np.int64([2])), o + ".i3"], "_x"
        )
        r = N("Concat", [xs, ys], "_e_xy", axis=3)
        r = N("Reshape", [r, const(o + "_s2", np.int64([1, P * H_, W_, 2]))], "_grid")
        r = N(
            "GridSample",
            [x, r],
            "_seen",
            mode="bilinear",
            padding_mode="zeros",
            align_corners=0,
        )
        r = N(
            "Reshape", [r, const(o + "_s3", np.int64([1, constant, P, H_ * W_]))], "_s"
        )
        k = N("Reshape", [mask, const(o + "_s4", np.int64([1, 1, P, H_ * W_]))], "_m")
        r = N("Mul", [r, k], "_t")
        r = N(
            "Reshape", [r, const(o + "_s5", np.int64([1, constant * P, H_, W_]))], "_u"
        )
        name = w + ".flat"
        PIECES[f"base.{H_}.{W_}.{KH}"] = (place, step)
        if not any(t.name == name for t in add):
            const(name, W.reshape(W.shape[0], constant * P, 1, 1))
        nodes.append(
            h.make_node(
                "Conv", [r, name, b], [o], name=o + "_conv", kernel_shape=[1, 1]
            )
        )
    nodes = [onnx.NodeProto.FromString(n.SerializeToString()) for n in nodes]
    del g.node[:]
    g.node.extend(nodes)
    g.initializer.extend(add)
    return onnx.shape_inference.infer_shapes(to_19(prune(m)))


def fold(m, name):
    """Fixes the input sizes and lets ONNX Runtime fold constants, without fusing any operators."""
    for v in m.graph.input:
        for d, s in zip(
            v.type.tensor_type.shape.dim, SHAPE.get(name, {}).get(v.name, [])
        ):
            d.dim_value = s
    with tempfile.TemporaryDirectory() as t:
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        so.optimized_model_filepath = t + "/a.onnx"
        so.intra_op_num_threads = 2
        onnx.save(m, t + "/in.onnx")
        ort.InferenceSession(
            t + "/in.onnx",
            so,
            providers=["CPUExecutionProvider"],
            disabled_optimizers=NOFUSE,
        )
        out = onnx.load(t + "/a.onnx")
    for i, n in enumerate(out.graph.node):
        n.name = n.name or f"n{i}"
        n.ClearField("doc_string")
    out = onnx.shape_inference.infer_shapes(out)
    return out


def order(m):
    """Sorts the operators topologically."""
    g = m.graph
    have = {t.name for t in g.initializer} | {i.name for i in g.input} | {""}
    todo = [onnx.NodeProto.FromString(n.SerializeToString()) for n in g.node]
    out = []
    while todo:
        rest = []
        for n in todo:
            if all(i in have for i in n.input):
                out.append(n)
                have |= set(n.output)
            else:
                rest.append(n)
        assert len(rest) < len(todo)
        todo = rest
    del g.node[:]
    g.node.extend(out)
    return m


def half(m, name):
    """Converts to 16-bit arithmetic, except for the operators in EXACT, with casts only between the two.

    ONNX Runtime's own converter also casts between two operators that both stay in 32 bits. In the detector, that turned
    squares above 65504 into infinity and rounded the coordinates."""
    exact = re.compile(EXACT[name])
    m = onnx.shape_inference.infer_shapes(m)
    g = m.graph
    inputs = {v.name for v in g.input}
    weights = {t.name: t for t in g.initializer}
    kind = {
        v.name: v.type.tensor_type.elem_type
        for v in [*g.value_info, *g.input, *g.output]
    } | {k: t.data_type for k, t in weights.items()}
    outs = {v.name for v in g.output}
    bits = {k: 32 for k in inputs}
    nodes = []
    add = {}
    have = set()
    full = 0

    def want(t, b):  # the name of tensor t with b bits
        if kind.get(t) != T.FLOAT:
            return t
        n = f"{t}.{b}"
        if t in weights:
            v = nh.to_array(weights[t])
            add.setdefault(
                n,
                nh.from_array(
                    v
                    if b == 32
                    else np.where(
                        (v != 0) & (abs(v) < 6e-8), np.sign(v) * np.float32(6e-8), v
                    ).astype(np.float16),
                    n,
                ),
            )
            return n
        if bits[t] == b:
            return t + ".16" if t in outs and b == 16 else t
        if n not in have:
            have.add(n)
            nodes.append(
                h.make_node(
                    "Cast",
                    [t + ".16" if t in outs and bits[t] == 16 else t],
                    [n],
                    name=n,
                    to=T.FLOAT if b == 32 else T.FLOAT16,
                )
            )
        return n

    for n in g.node:
        for o in n.output:
            if o and o not in kind:
                raise SystemExit(f"type of {o} ({n.op_type})")
        floats = any(kind.get(x) == T.FLOAT for x in [*n.input, *n.output])
        b = 32 if exact.search(n.output[0]) else 16
        full += floats and b == 32
        k = onnx.NodeProto.FromString(n.SerializeToString())
        del k.input[:]
        k.input.extend(
            [
                x
                if not x
                else want(x, 32 if n.op_type == "Resize" and j in (1, 2) else b)
                for j, x in enumerate(n.input)
            ]
        )
        for x in k.attribute:
            if (
                x.type == onnx.AttributeProto.TENSOR
                and x.t.data_type == T.FLOAT
                and b == 16
            ):
                x.t.CopyFrom(nh.from_array(nh.to_array(x.t).astype(np.float16)))
            if n.op_type == "Cast" and x.name == "to" and x.i == T.FLOAT and b == 16:
                x.i = T.FLOAT16
        for j, o in enumerate(n.output):
            if kind.get(o) == T.FLOAT:
                bits[o] = b
                if o in outs and b == 16:
                    k.output[j] = o + ".16"
        nodes.append(k)
        for o in n.output:
            if o in outs and kind[o] == T.FLOAT and b == 16:
                nodes.append(
                    h.make_node("Cast", [o + ".16"], [o], name=o + ".out", to=T.FLOAT)
                )
    keep = [
        onnx.TensorProto.FromString(t.SerializeToString())
        for t in g.initializer
        if t.data_type != T.FLOAT
    ]
    del g.node[:], g.initializer[:], g.value_info[:]
    g.node.extend(nodes)
    g.initializer.extend(keep + list(add.values()))
    print("   kept in 32 bits:", full, "of", len(nodes))
    return prune(m)


def store8(m, name, released):
    """Stores weights in 8 bits again if that gives exactly the same values."""
    src = {t.name: t for t in released.graph.initializer}
    pair = {}
    if name == "quality":
        for t in list(src.values()):
            if t.name.endswith("_quantized"):
                b = t.name[:-10]
                pair[b + ".f32"] = (t, src[b + "_zero_point"], src[b + "_scale"])
    else:
        cast = {
            n.input[0]: n.output[0]
            for n in released.graph.node
            if n.op_type == "Cast"
            and n.input[0] in src
            and src[n.input[0]].data_type == T.INT8
        }
        for n in released.graph.node:
            if n.op_type == "Mul":
                for a, b in cast.items():
                    if n.input[0] == b:
                        pair[n.output[0]] = (src[a], None, src[n.input[1]])
    g = m.graph
    nodes = []
    done = 0
    for t in list(g.initializer):
        if (
            re.sub(r"\.32$", "", t.name) in PIECES
        ):  # up to 14 MB as a table, so it is computed when the file is opened
            n = t.name
            g.initializer.remove(t)
            g.initializer.extend(
                [
                    nh.from_array(v, n + x)
                    for v, x in zip(PIECES[re.sub(r"\.32$", "", n)], (".p", ".k"))
                ]
            )
            nodes.append(h.make_node("Add", [n + ".p", n + ".k"], [n], name=n))
            continue
        base = re.sub(r"\.(16|32)$", "", t.name)
        flat = base.endswith(".flat")
        base = base.removesuffix(".flat")
        q = pair.get(base)
        if q is None or t.data_type not in (T.FLOAT16, T.FLOAT):
            continue
        whole = nh.to_array(q[0])
        zero = np.float32(nh.to_array(q[1])) if q[1] is not None else None
        scale = nh.to_array(q[2]).astype(np.float32)
        want = nh.to_array(t)
        if flat:  # the kernel (out, in, rows, columns) became (out, in * points, 1, 1), and so did its scales
            scale = np.broadcast_to(
                scale, whole.shape if scale.shape[0] == 1 else (len(whole), 1, 1, 1)
            )
            scale = (
                scale[:1].reshape(1, -1, 1, 1).copy()
                if scale.shape[1] > 1
                else scale.reshape(-1, 1, 1, 1).copy()
            )
            whole = whole.reshape(want.shape)
        wide = (whole.astype(np.float32) - (0 if zero is None else zero)) * scale
        if not np.array_equal(wide.astype(want.dtype), want):
            print("   not the same:", t.name)
            continue
        n = t.name
        full = t.data_type == T.FLOAT
        g.initializer.remove(t)
        g.initializer.extend(
            [nh.from_array(whole, n + ".w"), nh.from_array(scale, n + ".s")]
        )
        nodes.append(
            h.make_node("Cast", [n + ".w"], [n + ".c"], name=n + ".c", to=T.FLOAT)
        )
        c = n + ".c"
        if zero is not None:
            g.initializer.append(nh.from_array(zero, n + ".z"))
            nodes.append(h.make_node("Sub", [c, n + ".z"], [n + ".d"], name=n + ".d"))
            c = n + ".d"
        nodes.append(
            h.make_node("Mul", [c, n + ".s"], [n if full else n + ".m"], name=n + ".m")
        )
        if not full:
            nodes.append(
                h.make_node("Cast", [n + ".m"], [n], name=n + ".h", to=T.FLOAT16)
            )
        done += 1
    nodes += [onnx.NodeProto.FromString(n.SerializeToString()) for n in g.node]
    del g.node[:]
    g.node.extend(nodes)
    print("   stored in 8 bits:", done)
    return m


def save(m, path, released):
    """Copies the released file's metadata, checks the graph and writes it."""
    del m.metadata_props[:]
    h.set_model_props(m, {p.key: p.value for p in released.metadata_props})
    onnx.checker.check_model(m)
    onnx.save(m, path)
    size = os.path.getsize(path) / 1e6
    print(f"{path} {size:.1f} MB, {len(m.graph.node)} operators", flush=True)


REWRITE = dict(
    detect=lambda m: gpu_detect(fold(m, "detect")),
    species=lambda m: gpu_species(fold(m, "species")),
    cutout=lambda m: grid(fold(m, "cutout")),
    quality=lambda m: photo_only(unquantize(m)),
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", help="output directory")
    parser.add_argument(
        "model", nargs="*", help="detect, species, cutout or quality (default: all)"
    )
    parser.add_argument(
        "--released",
        default=os.path.expanduser("~/.cache/onnx-models"),
        help="directory with the files that beaker downloads",
    )
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name in args.model or FILE:
        path = f"{args.released}/{FILE[name]}.onnx"
        graph = fold(REWRITE[name](onnx.load(path)), name)
        copy = onnx.ModelProto.FromString(graph.SerializeToString())
        for version, m in (("gpu-f32", copy), ("gpu-f16", half(graph, name))):
            released = onnx.load(path)
            save(
                store8(m, name, released), f"{args.out}/{name}.{version}.onnx", released
            )
