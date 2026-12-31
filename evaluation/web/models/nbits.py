"""Writes versions of a model that multiply matrices in 8 or 4 bits: nbits.py MODEL... reads variants/MODEL-32.onnx

  nb8, nb4   MatMulNBits with one scale for every 32 weights and integer products (accuracy level 4)
  nb8f       the same weights as nb8, but floating-point products (accuracy level 1)
  dyn8       MatMulInteger with one scale for the whole input, computed at run time (dynamic quantization)

The remaining weights are stored in 8 bits, as in the released files. Unlike those, these models stay small in memory.
"""

import sys
import os
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
from onnxruntime.quantization import quantize_dynamic, QuantType


def rest(m):  # stores what the quantizer left in 8 bits, with one scale per row or column
    taken = {
        i
        for n in m.graph.node
        if n.op_type in ("MatMulNBits", "MatMulInteger", "DynamicQuantizeMatMul")
        for i in n.input
    }
    new = []
    tensors = list(m.graph.initializer)
    del m.graph.initializer[:]
    used = {i for n in m.graph.node for i in n.input}
    for t in tensors:
        if t.name not in used:
            continue
        if (
            t.data_type != T.FLOAT
            or t.name in taken
            or np.prod(t.dims) < 1024
            or len(t.dims) < 2
        ):
            m.graph.initializer.append(t)
            continue
        v = nh.to_array(t)
        best = None
        for ax in (0, 1):
            o = tuple(k for k in range(v.ndim) if k != ax)
            s = np.maximum(abs(v).max(o, keepdims=True) / 127, 1e-12)
            q = np.round(v / s).astype(np.int8)
            e = np.square(q * s - v).sum()
            if best is None or e < best[0]:
                best = (e, q, s.astype(np.float32))
        m.graph.initializer.extend(
            [
                nh.from_array(best[1], t.name + ".small"),
                nh.from_array(best[2], t.name + ".scale"),
            ]
        )
        new += [
            h.make_node("Cast", [t.name + ".small"], [t.name + ".wide"], to=T.FLOAT),
            h.make_node("Mul", [t.name + ".wide", t.name + ".scale"], [t.name]),
        ]
    new += [onnx.NodeProto.FromString(n.SerializeToString()) for n in m.graph.node]
    del m.graph.node[:]
    m.graph.node.extend(new)
    return m


for name in sys.argv[1:]:
    f = f"variants/{name}-32.onnx"
    for way, bits, level in (("nb8", 8, 4), ("nb4", 4, 4), ("nb8f", 8, 1)):
        m = onnx.load(f)
        for n in m.graph.node:
            n.name = n.name or n.output[0]
        q = MatMulNBitsQuantizer(
            m, bits=bits, block_size=32, is_symmetric=True, accuracy_level=level
        )
        q.process()
        m = rest(q.model.model)
        if not any(o.domain == "com.microsoft" for o in m.opset_import):
            m.opset_import.append(h.make_opsetid("com.microsoft", 1))
        onnx.save(m, f"variants/{name}-{way}.onnx")
        print(
            name,
            way,
            round(os.path.getsize(f"variants/{name}-{way}.onnx") / 1e6, 1),
            "MB, matrices",
            sum(n.op_type == "MatMulNBits" for n in m.graph.node),
            flush=True,
        )
    quantize_dynamic(
        f,
        f"variants/{name}-dyn8.onnx",
        op_types_to_quantize=["MatMul"],
        per_channel=True,
        weight_type=QuantType.QInt8,
        extra_options=dict(MatMulConstBOnly=True),
    )
    m = rest(onnx.load(f"variants/{name}-dyn8.onnx"))
    onnx.save(m, f"variants/{name}-dyn8.onnx")
    print(
        name,
        "dyn8",
        round(os.path.getsize(f"variants/{name}-dyn8.onnx") / 1e6, 1),
        "MB, matrices",
        sum(n.op_type == "MatMulInteger" for n in m.graph.node),
        flush=True,
    )
