#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "onnx", "onnxruntime"]
# ///
"""Count the multiplications that a model does for one photo or bird.

    uv run tools/operations.py MODEL.onnx...

The model runs once, so that the shapes of all tensors are known. Operations on the weights alone, which unpack them when the
model is opened, don't count. There are about as many additions as multiplications.

An add-on from add_on.py only works with its detector: `cat DETECTOR.onnx ADD_ON.onnx > BOTH.onnx`, and count the detector and
both. The joints are found for eight birds at a time.
"""

import argparse
from collections import Counter
from math import prod
from pathlib import Path

import numpy as np
import onnx
import onnxruntime

COUNTED = ("Conv", "ConvTranspose", "Gemm", "MatMul", "Mul")
TYPES = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(int64)": np.int64,
    "tensor(uint8)": np.uint8,
}


def count(path: Path) -> tuple[Counter, int]:
    """The multiplications by the type of the node, and the number of weights in these nodes."""
    model = onnx.load(path)
    graph = model.graph
    shapes = {weights.name: tuple(weights.dims) for weights in graph.initializer}
    fixed = set(shapes)
    named = {value.name for value in [*graph.input, *graph.output]} | fixed
    nodes = [node for node in graph.node if node.op_type in COUNTED]
    for name in sorted({name for n in nodes for name in [*n.input, *n.output]} - named):
        graph.output.append(onnx.helper.make_empty_tensor_value_info(name))

    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = (
        onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    )
    session = onnxruntime.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    inputs = {}
    for value in session.get_inputs():
        size = [side if isinstance(side, int) else 1 for side in value.shape]
        inputs[value.name] = np.ones(size, TYPES[value.type])
    names = [value.name for value in session.get_outputs()]
    values = inputs | dict(zip(names, session.run(None, inputs), strict=True))
    shapes |= {name: np.shape(value) for name, value in values.items()}

    found, weights = Counter(), {}
    for node in graph.node:
        if all(name in fixed or not name for name in node.input):
            fixed.update(node.output)
            continue
        if node.op_type not in COUNTED:
            continue
        first, second = (shapes[name] for name in node.input[:2])
        out = prod(shapes[node.output[0]])
        if node.op_type == "Mul":
            found["Mul"] += out
            continue
        if node.input[1] in fixed:
            weights[node.input[1]] = prod(second)
        if node.op_type == "Conv":
            found["Conv"] += out * prod(second[1:])
        elif node.op_type == "ConvTranspose":
            found["ConvTranspose"] += prod(first) * prod(second[1:])
        else:
            turned = any(a.name == "transA" and a.i for a in node.attribute)
            found[node.op_type] += out * first[0 if turned else -1]
    return found, sum(weights.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", type=Path, nargs="+", metavar="MODEL")
    for path in parser.parse_args().models:
        found, weights = count(path)
        kinds = ", ".join(f"{kind} {n / 1e9:.2f}" for kind, n in found.most_common())
        print(
            f"{path.name}: {found.total() / 1e9:.2f} billion multiplications ({kinds}), {weights / 1e6:.1f} million weights"
        )


if __name__ == "__main__":
    main()
