"""Measures how small the weights get with rounding and compression: variants.py MODEL FULL.onnx [FORMATS]

For each format this prints the size of the weights and the graph, uncompressed and with Brotli and gzip. It also writes
variants/MODEL-FORMAT.onnx, which has the rounded weights as 32-bit floats, to compare its answers with loss.py.

  16           16-bit floats
  8, 6, 5, 4   integers with one scale per row or per column, whichever has the smaller error (as in tools/shrink.py)
  4b           matrices in 4 bits with a scale for every 32 weights, as MatMulNBits stores them, and the rest in 8 bits
"""

import sys
import zlib
import brotli
import numpy as np
import onnx
import time
from onnx import numpy_helper as nh, TensorProto as T

model, full = sys.argv[1:3]
ways = sys.argv[3].split(",") if len(sys.argv) > 3 else ["16", "8", "6", "5", "4", "4b"]
m = onnx.load(full)
half = {
    t.name: t for t in m.graph.initializer if t.data_type == T.FLOAT16
}  # the full cutout model is published in 16 bits
for n in list(m.graph.node):
    if n.op_type == "Cast" and n.input[0] in half:
        t = half.pop(n.input[0])
        m.graph.initializer.remove(t)
        m.graph.initializer.append(
            nh.from_array(nh.to_array(t).astype(np.float32), n.output[0])
        )
        m.graph.node.remove(n)
if not __import__("os").path.exists(f"variants/{model}-32.onnx"):
    onnx.save(m, f"variants/{model}-32.onnx")
of_matmul = {n.input[1] for n in m.graph.node if n.op_type == "MatMul"} | {
    n.input[1]
    for n in m.graph.node
    if n.op_type == "Gemm" and any(a.name == "transB" and not a.i for a in n.attribute)
}


def packed(q, bits):  # signed integers of `bits` bits, without gaps
    u = (q.astype(np.int16).ravel() + (1 << (bits - 1))).astype(np.uint8)
    return np.packbits(np.unpackbits(u[:, None], axis=1)[:, 8 - bits :]).tobytes()


def per_channel(v, bits):
    top = 2 ** (bits - 1) - 1
    best = None
    for ax in (0, 1):
        o = tuple(k for k in range(v.ndim) if k != ax)
        s = np.maximum(abs(v).max(o, keepdims=True) / top, 1e-12)
        q = np.round(v / s)
        e = np.square(q * s - v).sum()
        if best is None or e < best[0]:
            best = (e, q.astype(np.int8), s.astype(np.float32))
    return best[1], best[2]


def blocks(
    v,
):  # symmetric quantization to -8..7, in blocks of 32 along the inner dimension of the product
    r, c = v.shape
    p = -r % 32
    w = np.pad(v, ((0, p), (0, 0))).reshape(-1, 32, c)
    i = abs(w).argmax(1, keepdims=True)
    s = np.take_along_axis(w, i, 1) / -8
    s[s == 0] = 1e-12
    q = np.clip(np.round(w / s), -8, 7).astype(np.int8)
    return q, s.astype(np.float32), (q * s).reshape(-1, c)[:r]


for way in ways:
    out = onnx.ModelProto()
    out.CopyFrom(m)
    codes = []
    raw = 0
    rest = []
    se = ss = 0
    for t in out.graph.initializer:
        v = nh.to_array(t)
        if t.data_type != T.FLOAT or v.size < 1024:
            rest.append(v.tobytes())
            continue
        if way == "16" or v.ndim < 2:
            h = v.astype(np.float16)
            new = h.astype(np.float32)
            b = h.tobytes()
            a = np.frombuffer(b, np.uint8).reshape(-1, 2)
            codes.append(a[:, 1].tobytes() + a[:, 0].tobytes())
            raw += len(b)
        elif way == "4b" and t.name in of_matmul and v.ndim == 2:
            q, s, new = blocks(v)
            s16 = s.astype(np.float16)
            codes.append(packed(q, 4))
            codes.append(s16.tobytes())
            raw += q.size // 2 + s16.nbytes
        else:
            bits = 8 if way == "4b" else int(way)
            q, s = per_channel(v, bits)
            new = q * s
            codes.append(q.tobytes() if bits > 4 else packed(q, 4))
            codes.append(s.tobytes())
            raw += q.size * bits // 8 + s.nbytes
        new = np.asarray(new, np.float32)
        se += np.square(new - v, dtype=np.float64).sum()
        ss += np.square(v, dtype=np.float64).sum()
        t.CopyFrom(nh.from_array(new, t.name))
    bare = onnx.ModelProto()
    bare.CopyFrom(m)
    del bare.graph.initializer[:]
    rest.append(bare.SerializeToString())
    rest = b"".join(rest)
    t0 = time.time()
    z = brotli.compress(b"".join(codes), quality=11, lgwin=24)
    zr = brotli.compress(rest, quality=11, lgwin=24)
    onnx.save(out, f"variants/{model}-{way}.onnx")
    gz = len(zlib.compress(b"".join(codes), 9)) + len(zlib.compress(rest, 9))
    print(
        f"{model:8} {way:>3}  stored {(raw + len(rest)) / 1e6:6.1f} MB  brotli {(len(z) + len(zr)) / 1e6:6.1f} MB  gzip {gz / 1e6:6.1f} MB  (graph and small tensors {len(rest) / 1e6:.2f} -> {len(zr) / 1e6:.2f})  error of weights {100 * (se / ss) ** 0.5:.2f}%  {time.time() - t0:.0f}s",
        flush=True,
    )
