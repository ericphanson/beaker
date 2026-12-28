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

The output of the model changes slightly, so evaluate the result before you use it.
"""

import argparse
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


def shrink(model: onnx.ModelProto, bits: int, keep: tuple[str, ...] = ()) -> None:
    tensors, nodes = [], []
    for tensor in model.graph.initializer:
        small = np.prod(tensor.dims) < 1024
        if small or tensor.data_type != TensorProto.FLOAT or tensor.name.endswith(keep):
            tensors.append(tensor)
            continue
        name, values = tensor.name, numpy_helper.to_array(tensor)
        if bits == 16 or values.ndim < 2:
            whole, scale = values.astype(np.float16), None
        else:
            whole, scale = in_8_bits(values)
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


def in_8_bits(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tries = []
    for axis in (0, 1):
        others = tuple(k for k in range(values.ndim) if k != axis)
        scale = np.maximum(abs(values).max(others, keepdims=True) / 127, 1e-12)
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
        "--keep",
        nargs="+",
        default=[],
        help="ends of the names of tensors that stay as they are, such as positions",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model = onnx.load(args.model)
    widen(model)
    shrink(model, args.bits, tuple(args.keep))
    onnx.save(model, args.out)
    before, after = (path.stat().st_size / 1e6 for path in (args.model, args.out))
    print(f"{before:.1f} MB to {after:.1f} MB")


if __name__ == "__main__":
    main()
