#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "onnx>=1.19"]
# ///
"""Reduce the size of an ONNX model by storing its weights with 8 or 16 bits.

    tools/shrink.py model.onnx --bits 8 --out model-small.onnx

ONNX Runtime converts the weights back to 32 bits when it loads the file, so the model is as fast as before. With 8 bits,
each row or column of a matrix (or each channel of a convolution) has its own scale. The script uses rows or columns,
depending on which results in the smaller error. Small tensors are not changed.

With --levels, the rows or columns are rounded to fewer different values, so that the file becomes smaller when a web server
compresses it with gzip. The number is the root mean square of a row in rounding steps. It is about 28 without the option, and
6 to 8 usually change the results very little.

The output of the model changes slightly, so evaluate the result before you use it.
"""

import argparse
import gzip
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def widen(model: onnx.ModelProto) -> None:
    """Converts weights that are stored as 16-bit floats back to 32 bits."""
    half = {
        t.name: t for t in model.graph.initializer if t.data_type == TensorProto.FLOAT16
    }
    for node in list(model.graph.node):
        if node.op_type == "Cast" and node.input[0] in half:
            tensor = half.pop(node.input[0])
            values = numpy_helper.to_array(tensor).astype(np.float32)
            model.graph.initializer.remove(tensor)
            model.graph.initializer.append(
                numpy_helper.from_array(values, node.output[0])
            )
            model.graph.node.remove(node)


def shrink(model: onnx.ModelProto, bits: int, levels: float | None = None) -> None:
    tensors, nodes = [], []
    for tensor in model.graph.initializer:
        if tensor.data_type != TensorProto.FLOAT or np.prod(tensor.dims) < 1024:
            tensors.append(tensor)
            continue
        name, values = tensor.name, numpy_helper.to_array(tensor)
        if bits == 16 or values.ndim < 2:
            whole, scale = values.astype(np.float16), None
        else:
            whole, scale = in_8_bits(values, levels)
        tensors.append(numpy_helper.from_array(whole, name + ".small"))
        wide = name if scale is None else name + ".wide"
        nodes.append(
            helper.make_node("Cast", [name + ".small"], [wide], to=TensorProto.FLOAT)
        )
        if scale is not None:
            tensors.append(numpy_helper.from_array(scale, name + ".scale"))
            nodes.append(helper.make_node("Mul", [wide, name + ".scale"], [name]))
    nodes += model.graph.node
    del model.graph.initializer[:], model.graph.node[:]
    model.graph.initializer.extend(tensors)
    model.graph.node.extend(nodes)


def in_8_bits(
    values: np.ndarray, levels: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    tries = []
    for axis in (0, 1):
        others = tuple(k for k in range(values.ndim) if k != axis)
        scale = np.maximum(abs(values).max(others, keepdims=True) / 127, 1e-12)
        if levels:
            size = np.sqrt(np.square(values).mean(others, keepdims=True))
            scale = np.maximum(scale, size / levels)
        whole = np.round(values / scale).astype(np.int8)
        tries.append((np.square(whole * scale - values).sum(), whole, scale))
    _, whole, scale = min(tries, key=lambda t: t[0])
    return whole, scale.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", type=Path)
    parser.add_argument("--bits", type=int, choices=(8, 16), default=8)
    parser.add_argument(
        "--levels", type=float, help="round 8-bit weights more coarsely, for gzip"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model = onnx.load(args.model)
    widen(model)
    shrink(model, args.bits, args.levels)
    onnx.save(model, args.out)
    before, after = (path.stat().st_size / 1e6 for path in (args.model, args.out))
    packed = len(gzip.compress(args.out.read_bytes(), 6)) / 1e6
    print(f"{before:.1f} MB to {after:.1f} MB, {packed:.1f} MB with gzip")


if __name__ == "__main__":
    main()
